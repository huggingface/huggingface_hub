# Copyright 2019-present, the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import inspect
import itertools
import json
import os
import re
import struct
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import wraps
from itertools import islice
from pathlib import Path, PurePosixPath
from secrets import token_hex
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TypeVar, cast, get_args, overload
from urllib.parse import quote

import httpcore2
import httpx2
from tqdm import tqdm as base_tqdm

from . import constants
from ._eval_results import EvalResultEntry, parse_eval_result_entries
from ._inference_endpoints import (
    InferenceCatalogModel,
    InferenceEndpoint,
    InferenceEndpointHardware,
    InferenceEndpointScalingMetric,
    InferenceEndpointType,
    _build_endpoint_image_payload,
    _set_parallelism_in_image,
)
from ._jobs_api import (
    DEFAULT_UV_IMAGE,
    TERMINAL_JOB_STAGES,
    JobHardware,
    JobHardwareInfo,
    JobInfo,
    JobSpec,
    JobStage,
    ScheduledJobInfo,
    _build_expose_payload,
    _create_job_spec,
    _default_job_name_from_image,
    _default_job_name_from_script,
    _derive_job_volume_name,
)
from ._revision import ResolvedRevision
from ._space_api import (
    INTERMEDIATE_SPACE_STAGES,
    SpaceHardware,
    SpaceRuntime,
    SpaceSearchResult,
    SpaceSecret,
    SpaceTemplate,
    SpaceVariable,
    Volume,
    ZeroGpuQuota,
)
from .community import (
    Discussion,
    DiscussionComment,
    DiscussionStatusChange,
    DiscussionTitleChange,
    DiscussionWithDetails,
    deserialize_event,
)
from .errors import (
    BadRequestError,
    BucketBatchError,
    EntryNotFoundError,
    FileDuplicationError,
    GatedRepoError,
    HfHubHTTPError,
    HfUriError,
    LocalTokenNotFoundError,
    OfflineModeIsEnabled,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    RevisionResolutionError,
)
from .repocard_data import DatasetCardData, ModelCardData, SpaceCardData
from .utils import (
    DEFAULT_IGNORE_PATTERNS,
    HfUri,
    NotASafetensorsRepoError,
    SafetensorsFileMetadata,
    SafetensorsParsingError,
    SafetensorsRepoMetadata,
    TensorInfo,
    _paginate_pages,
    build_hf_headers,
    chunk_iterable,
    experimental,
    filter_repo_objects,
    fix_hf_endpoint_in_url,
    get_session,
    get_token,
    hf_raise_for_status,
    http_backoff,
    logging,
    paginate,
    parse_datetime,
    parse_hf_uri,
    parse_xet_file_data_from_response,
    validate_hf_hub_args,
)
from .utils._auth import _get_token_from_environment, _get_token_from_file, _get_token_from_google_colab
from .utils._http import (
    _DEFAULT_RETRY_ON_EXCEPTIONS,
    _DEFAULT_RETRY_ON_STATUS_CODES,
    _httpx2_follow_hub_redirects_with_backoff,
    flag_as_download_call,
)
from .utils._runtime import is_xet_available
from .utils._typing import CallableT
from .utils.endpoint_helpers import _is_emission_within_threshold


if TYPE_CHECKING:
    from ._buckets import (
        BucketFile,
        BucketFileMetadata,
        BucketFolder,
        BucketInfo,
        BucketUrl,
        SyncPlan,
        _BucketAddFile,
        _BucketCopyFile,
        _BucketDeleteFile,
    )
    from ._commit_api import CommitOperation, CommitOperationAdd, CommitOperationCopy, CommitOperationDelete
    from ._dataset_viewer import DatasetParquetEntry
    from .file_download import DryRunFileInfo, HfFileMetadata
    from .inference._providers import PROVIDER_T
    from .utils._verification import FolderVerification
    from .utils._xet_progress_reporting import XetUploadProgressReporter


R = TypeVar("R")  # Return type
CollectionItemType_T = Literal["model", "dataset", "space", "paper", "collection", "bucket"]
CollectionSort_T = Literal["lastModified", "trending", "upvotes"]
RepoVisibility_T = Literal["public", "private", "protected"]
ResourceGroupRepoType_T = Literal["model", "dataset", "space", "bucket", "container"]
ResourceGroupRole_T = Literal["admin", "write", "contributor", "read", "no_access", "inherit"]
ResourceGroupAutoJoinScope_T = Literal["all", "read_plus"]
ResourceGroupSpendLimit_T = Literal["total", "inferenceProviders", "spaces", "jobs", "endpoints"]
ResourceGroupItemType_T = Literal["model", "dataset", "space", "bucket", "container", "collection", "blog"]
_RESOURCE_GROUP_ITEM_PATHS: dict[str, str] = {
    "model": "models",
    "dataset": "datasets",
    "space": "spaces",
    "bucket": "buckets",
    "container": "containers",
    "collection": "collections",
    "blog": "blog",
}

ExpandModelProperty_T = Literal[
    "author",
    "baseModels",
    "cardData",
    "childrenModelCount",
    "config",
    "createdAt",
    "disabled",
    "downloads",
    "downloadsAllTime",
    "evalResults",
    "gated",
    "gguf",
    "hashAlgorithm",
    "inference",
    "inferenceProviderMapping",
    "lastModified",
    "library_name",
    "likes",
    "mask_token",
    "model-index",
    "pipeline_tag",
    "private",
    "resourceGroup",
    "safetensors",
    "sha",
    "siblings",
    "spaces",
    "storageVersion",
    "tags",
    "transformersInfo",
    "trendingScore",
    "usedStorage",
    "widgetData",
]

ExpandDatasetProperty_T = Literal[
    "author",
    "cardData",
    "citation",
    "createdAt",
    "description",
    "disabled",
    "downloads",
    "downloadsAllTime",
    "gated",
    "hashAlgorithm",
    "lastModified",
    "likes",
    "mainSize",
    "paperswithcode_id",
    "private",
    "resourceGroup",
    "sha",
    "siblings",
    "storageVersion",
    "tags",
    "trendingScore",
    "usedStorage",
]

ExpandSpaceProperty_T = Literal[
    "author",
    "cardData",
    "createdAt",
    "datasets",
    "disabled",
    "hashAlgorithm",
    "lastModified",
    "likes",
    "models",
    "private",
    "region",
    "resourceGroup",
    "runtime",
    "sdk",
    "sha",
    "siblings",
    "storageVersion",
    "subdomain",
    "tags",
    "trendingScore",
    "usedStorage",
    "visibility",
]

ModelSort_T = Literal["created_at", "downloads", "last_modified", "likes", "trending_score"]
DatasetSort_T = Literal["created_at", "downloads", "last_modified", "likes", "trending_score"]
SpaceSort_T = Literal["created_at", "last_modified", "likes", "trending_score"]
DailyPapersSort_T = Literal["publishedAt", "trending"]

REPO_REGIONS = Literal["us", "eu"]

USERNAME_PLACEHOLDER = "hf_user"
_REGEX_DISCUSSION_URL = re.compile(r".*/discussions/(\d+)")
_REGEX_HTTP_PROTOCOL = re.compile(r"https?://")

_CREATE_COMMIT_NO_REPO_ERROR_MESSAGE = (
    "\nNote: Creating a commit assumes that the repo already exists on the"
    " Huggingface Hub. Please use `create_repo` if it's not the case."
)
_AUTH_CHECK_NO_REPO_ERROR_MESSAGE = (
    "\nNote: The repository either does not exist or you do not have access rights."
    " Please check the repository ID and your access permissions."
    " If this is a private repository, ensure that your token is correct."
)
_BUCKET_PATHS_INFO_BATCH_SIZE = 1000
_BUCKET_BATCH_ADD_CHUNK_SIZE = 1000
_BUCKET_BATCH_DELETE_CHUNK_SIZE = 1000
_BUCKET_BATCH_MAX_LISTED_FAILURES = 10  # in the error message; the full list is on `BucketBatchError.failures`

# Same formats as the Hub web editor accepts for Discussion and Pull Request attachments
_ATTACHMENT_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}

# Regex used to match special revisions with "/" in them (see #1710)
SPECIAL_REFS_REVISION_REGEX = re.compile(
    r"""
    (^refs\/convert\/\w+)     # `refs/convert/parquet` revisions
    |
    (^refs\/pr\/\d+)          # PR revisions
    """,
    re.VERBOSE,
)

logger = logging.get_logger(__name__)


def _is_transient_error(err: Exception) -> bool:
    """Whether an error is worth retrying when polling: network errors and 408/429/5xx responses."""
    if isinstance(err, HfHubHTTPError):
        return err.response.status_code in _DEFAULT_RETRY_ON_STATUS_CODES
    return isinstance(err, _DEFAULT_RETRY_ON_EXCEPTIONS)


def _resolve_repo_visibility(
    *,
    private: bool | None,
    visibility: RepoVisibility_T | None,
    repo_type: str | None,
) -> RepoVisibility_T | None:
    if private is not None and visibility is not None:
        raise ValueError("Received both `private` and `visibility` arguments. Please provide only one of them.")

    if visibility is None:
        if private is None:
            return None
        return "private" if private else "public"

    if visibility == "protected" and repo_type != constants.REPO_TYPE_SPACE:
        raise ValueError("Only Spaces can be 'protected'. Please set visibility to 'public' or 'private'.")
    return visibility


@dataclass
class LastCommitInfo(dict):
    oid: str
    title: str
    date: datetime

    def __post_init__(self):  # hack to make LastCommitInfo backward compatible
        self.update(asdict(self))


@dataclass
class BlobLfsInfo(dict):
    size: int
    sha256: str
    pointer_size: int

    def __post_init__(self):  # hack to make BlobLfsInfo backward compatible
        self.update(asdict(self))


@dataclass
class BlobSecurityInfo(dict):
    safe: bool  # duplicate information with "status" field, keeping it for backward compatibility
    status: str
    av_scan: dict | None
    pickle_import_scan: dict | None

    def __post_init__(self):  # hack to make BlogSecurityInfo backward compatible
        self.update(asdict(self))


@dataclass
class TransformersInfo(dict):
    auto_model: str
    custom_class: str | None = None
    # possible `pipeline_tag` values: https://github.com/huggingface/huggingface.js/blob/3ee32554b8620644a6287e786b2a83bf5caf559c/packages/tasks/src/pipelines.ts#L72
    pipeline_tag: str | None = None
    processor: str | None = None

    def __post_init__(self):  # hack to make TransformersInfo backward compatible
        self.update(asdict(self))


@dataclass
class SafeTensorsInfo(dict):
    parameters: dict[str, int]
    total: int
    total_file_size: int | None = None

    def __post_init__(self):  # hack to make SafeTensorsInfo backward compatible
        self.update(asdict(self))


@dataclass
class CommitInfo(str):
    """Data structure containing information about a newly created commit.

    Returned by any method that creates a commit on the Hub: [`create_commit`], [`upload_file`], [`upload_folder`],
    [`delete_file`], [`delete_folder`]. It inherits from `str` for backward compatibility but using methods specific
    to `str` is deprecated.

    Attributes:
        commit_url (`str`):
            Url where to find the commit.

        commit_message (`str`):
            The summary (first line) of the commit that has been created.

        commit_description (`str`):
            Description of the commit that has been created. Can be empty.

        oid (`str`):
            Commit hash id. Example: `"91c54ad1727ee830252e457677f467be0bfd8a57"`.

        pr_url (`str`, *optional*):
            Url to the PR that has been created, if any. Populated when `create_pr=True`
            is passed.

        pr_revision (`str`, *optional*):
            Revision of the PR that has been created, if any. Populated when
            `create_pr=True` is passed. Example: `"refs/pr/1"`.

        pr_num (`int`, *optional*):
            Number of the PR discussion that has been created, if any. Populated when
            `create_pr=True` is passed. Can be passed as `discussion_num` in
            [`get_discussion_details`]. Example: `1`.

        repo_url (`RepoUrl`):
            Repo URL of the commit containing info like repo_id, repo_type, etc.
    """

    commit_url: str
    commit_message: str
    commit_description: str
    oid: str
    _endpoint: str | None = field(default=None, repr=False)
    pr_url: str | None = None

    # Computed from `commit_url` in `__post_init__`
    repo_url: RepoUrl = field(init=False)

    # Computed from `pr_url` in `__post_init__`
    pr_revision: str | None = field(init=False)
    pr_num: int | None = field(init=False)

    def __new__(cls, commit_url: str, *args, **kwargs):
        return str.__new__(cls, commit_url)

    def __reduce__(self):
        # without this, pickle/copy rebuild the instance from its string value only, losing the attributes
        return self.__class__, (
            self.commit_url,
            self.commit_message,
            self.commit_description,
            self.oid,
            self._endpoint,
            self.pr_url,
        )

    def __post_init__(self):
        """Populate pr-related fields after initialization.

        See https://docs.python.org/3.10/library/dataclasses.html#post-init-processing.
        """
        # Repo info
        self.repo_url = RepoUrl(self.commit_url.split("/commit/")[0], endpoint=self._endpoint)

        # PR info
        if self.pr_url is not None:
            self.pr_revision = _parse_revision_from_pr_url(self.pr_url)
            self.pr_num = int(self.pr_revision.split("/")[-1])
        else:
            self.pr_revision = None
            self.pr_num = None


@dataclass
class AccessRequest:
    """Data structure containing information about a user access request.

    Attributes:
        username (`str`, *optional*):
            Username of the user who requested access. `None` if the repo is configured to not share usernames of
            requesters. In that case, use `request_id` to accept, reject or cancel the request.
        request_id (`str`):
            Id of the access request. Always set, even if the username is not shared.
        fullname (`str`, *optional*):
            Fullname of the user who requested access. `None` if the repo is configured to not share usernames of
            requesters.
        email (`str`, *optional*):
            Email of the user who requested access. `None` if the user was granted access manually or if the repo is
            configured to not share emails of requesters.
        timestamp (`datetime`):
            Timestamp of the request.
        status (`Literal["pending", "accepted", "rejected"]`):
            Status of the request. Can be one of `["pending", "accepted", "rejected"]`.
        fields (`dict[str, Any]`, *optional*):
            Additional fields filled by the user in the gate form.
    """

    username: str | None
    request_id: str
    fullname: str | None
    email: str | None
    timestamp: datetime
    status: Literal["pending", "accepted", "rejected"]

    # Additional fields filled by the user in the gate form
    fields: dict[str, Any] | None = None


@dataclass
class WebhookWatchedItem:
    """Data structure containing information about the items watched by a webhook.

    Attributes:
        type (`Literal["bucket", "dataset", "model", "org", "space", "user"]`):
            Type of the item to be watched. Can be one of `["bucket", "dataset", "model", "org", "space", "user"]`.
        name (`str`):
            Name of the item to be watched. Can be the username, organization name, model name, dataset name, space name
            or bucket name.
    """

    type: Literal["bucket", "dataset", "model", "org", "space", "user"]
    name: str


@dataclass
class WebhookInfo:
    """Data structure containing information about a webhook.

    One of `url` or `job` is specified, but not both.

    Attributes:
        id (`str`):
            ID of the webhook.
        url (`str`, *optional*):
            URL of the webhook.
        job (`JobSpec`, *optional*):
            Specifications of the Job to trigger.
        watched (`list[WebhookWatchedItem]`):
            List of items watched by the webhook, see [`WebhookWatchedItem`].
        domains (`list[WEBHOOK_DOMAIN_T]`):
            List of domains the webhook is watching. Can be one of `["repo", "discussion"]`.
        secret (`str`, *optional*):
            Secret of the webhook.
        disabled (`bool`):
            Whether the webhook is disabled or not.
    """

    id: str
    url: str | None
    job: JobSpec | None
    watched: list[WebhookWatchedItem]
    domains: list[constants.WEBHOOK_DOMAIN_T]
    secret: str | None
    disabled: bool


class RepoUrl(str):
    """Subclass of `str` describing a repo URL on the Hub.

    `RepoUrl` is returned by `HfApi.create_repo`. It inherits from `str` for backward
    compatibility. At initialization, the URL is parsed to populate properties:
    - endpoint (`str`)
    - namespace (`str`)
    - repo_name (`str`)
    - repo_id (`str`)
    - repo_type (`Literal["model", "dataset", "space"]`)
    - url (`str`)

    Args:
        url (`Any`):
            String value of the repo url.
        endpoint (`str`, *optional*):
            Endpoint of the Hub. Defaults to <https://huggingface.co>.

    Example:
    ```py
    >>> RepoUrl('https://huggingface.co/openai-community/gpt2')
    RepoUrl('https://huggingface.co/openai-community/gpt2', endpoint='https://huggingface.co', repo_type='model', repo_id='openai-community/gpt2')

    >>> RepoUrl('https://hub-ci.huggingface.co/datasets/dummy_user/dummy_dataset', endpoint='https://hub-ci.huggingface.co')
    RepoUrl('https://hub-ci.huggingface.co/datasets/dummy_user/dummy_dataset', endpoint='https://hub-ci.huggingface.co', repo_type='dataset', repo_id='dummy_user/dummy_dataset')

    >>> RepoUrl('hf://datasets/my-user/my-dataset')
    RepoUrl('hf://datasets/my-user/my-dataset', endpoint='https://huggingface.co', repo_type='dataset', repo_id='my-user/my-dataset')

    >>> HfApi().create_repo("dummy_model")
    RepoUrl('https://huggingface.co/Wauplin/dummy_model', endpoint='https://huggingface.co', repo_type='model', repo_id='Wauplin/dummy_model')
    ```

    Raises:
        [`~errors.HfUriError`]:
            If the URL cannot be parsed (e.g. canonical single-segment repo, or unknown `repo_type`).
    """

    def __new__(cls, url: Any, endpoint: str | None = None):
        url = fix_hf_endpoint_in_url(url, endpoint=endpoint)
        return super().__new__(cls, url)

    def __init__(self, url: Any, endpoint: str | None = None) -> None:
        super().__init__()
        self.endpoint = endpoint or constants.ENDPOINT

        # Parse with the shared 'parse_hf_uri' parser, which handles 'hf://' URIs as well as Hugging
        # Face web URLs (including ones on this custom 'endpoint'). If that fails, the input is a bare
        # '<namespace>/<name>' id, which we reparse as an 'hf://' URI.
        raw = str(self)
        try:
            parsed = parse_hf_uri(raw, endpoint=self.endpoint)
        except HfUriError:
            if "://" in raw:
                raise  # it was a URL: the original error is authoritative, don't retry as a bare id
            parsed = parse_hf_uri(f"{constants.HF_PROTOCOL}{raw}")

        # Populate fields ('parsed.id' is always '<namespace>/<name>').
        self.namespace, self.repo_name = parsed.id.split("/")
        self.repo_id = parsed.id
        self.repo_type = parsed.type
        self.url = str(self)  # just in case it's needed

    def __repr__(self) -> str:
        return f"RepoUrl('{self}', endpoint='{self.endpoint}', repo_type='{self.repo_type}', repo_id='{self.repo_id}')"


class DuplicatedRepoUrl(RepoUrl):
    """[`RepoUrl`] returned by [`duplicate_repo`].

    Attributes:
        files_copy_pending (`bool`):
            `True` if the LFS/Xet files of the new repo are still being copied in the background. Until the copy is
            complete, downloading these files may fail.
    """

    files_copy_pending: bool = False


def _resolve_copy_target_path(
    src_file_path: str,
    src_root_path: str | None,
    is_single_file: bool,
    destination_path: str,
    destination_is_directory: bool,
    destination_exists_as_directory: bool,
    merge_contents: bool,
) -> str:
    basename = src_file_path.rsplit("/", 1)[-1]
    if is_single_file:
        if destination_path == "":
            return basename
        if destination_is_directory:
            return f"{destination_path.rstrip('/')}/{basename}"
        return destination_path

    if src_root_path is None:
        rel_path = src_file_path
    elif src_file_path.startswith(src_root_path + "/"):
        rel_path = src_file_path[len(src_root_path) + 1 :]
    elif src_file_path == src_root_path:
        rel_path = src_file_path.rsplit("/", 1)[-1]
    else:
        raise ValueError(f"Unexpected source path while copying folder: '{src_file_path}'.")

    if rel_path == "":
        raise ValueError("Cannot copy an empty relative path.")

    # Rsync-style trailing slash on source means "copy contents of" — skip nesting.
    # Without trailing slash, match `cp -r` behavior: nest source folder inside
    # existing destination directory. Non-existing destination always uses rename semantics.
    if destination_exists_as_directory and src_root_path is not None and not merge_contents:
        src_dir_basename = src_root_path.rsplit("/", 1)[-1]
        rel_path = f"{src_dir_basename}/{rel_path}"

    if destination_path == "":
        return rel_path
    return f"{destination_path.rstrip('/')}/{rel_path}"


@dataclass
class RepoSibling:
    """
    Contains basic information about a repo file inside a repo on the Hub.

    > [!TIP]
    > All attributes of this class are optional except `rfilename`. This is because only the file names are returned when
    > listing repositories on the Hub (with [`list_models`], [`list_datasets`] or [`list_spaces`]). If you need more
    > information like file size, blob id or lfs details, you must request them specifically from one repo at a time
    > (using [`model_info`], [`dataset_info`] or [`space_info`]) as it adds more constraints on the backend server to
    > retrieve these.

    Attributes:
        rfilename (str):
            file name, relative to the repo root.
        size (`int`, *optional*):
            The file's size, in bytes. This attribute is defined when `files_metadata` argument of [`repo_info`] is set
            to `True`. It's `None` otherwise.
        blob_id (`str`, *optional*):
            The file's git OID. This attribute is defined when `files_metadata` argument of [`repo_info`] is set to
            `True`. It's `None` otherwise.
        lfs (`BlobLfsInfo`, *optional*):
            The file's LFS metadata. This attribute is defined when`files_metadata` argument of [`repo_info`] is set to
            `True` and the file is stored with Git LFS. It's `None` otherwise.
    """

    rfilename: str
    size: int | None = None
    blob_id: str | None = None
    lfs: BlobLfsInfo | None = None


@dataclass
class RepoFile:
    """
    Contains information about a file on the Hub.

    Attributes:
        path (str):
            file path relative to the repo root.
        size (`int`):
            The file's size, in bytes.
        blob_id (`str`):
            The file's git OID.
        lfs (`BlobLfsInfo`, *optional*):
            The file's LFS metadata.
        xet_hash (`str`, *optional*):
            The file's Xet hash.
        last_commit (`LastCommitInfo`, *optional*):
            The file's last commit metadata. Only defined if [`list_repo_tree`] and [`get_paths_info`]
            are called with `expand=True`.
        security (`BlobSecurityInfo`, *optional*):
            The file's security scan metadata. Only defined if [`list_repo_tree`] and [`get_paths_info`]
            are called with `expand=True`.
    """

    path: str
    size: int
    blob_id: str
    lfs: BlobLfsInfo | None = None
    xet_hash: str | None = None
    last_commit: LastCommitInfo | None = None
    security: BlobSecurityInfo | None = None

    def __init__(self, **kwargs):
        self.path = kwargs.pop("path")
        self.size = kwargs.pop("size")
        self.blob_id = kwargs.pop("oid")
        lfs = kwargs.pop("lfs", None)
        if lfs is not None:
            lfs = BlobLfsInfo(size=lfs["size"], sha256=lfs["oid"], pointer_size=lfs["pointerSize"])
        self.lfs = lfs
        self.xet_hash = kwargs.pop("xetHash", None)
        last_commit = kwargs.pop("lastCommit", None) or kwargs.pop("last_commit", None)
        if last_commit is not None:
            last_commit = LastCommitInfo(
                oid=last_commit["id"], title=last_commit["title"], date=parse_datetime(last_commit["date"])
            )
        self.last_commit = last_commit
        security = kwargs.pop("securityFileStatus", None)
        if security is not None:
            safe = security["status"] == "safe"
            security = BlobSecurityInfo(
                safe=safe,
                status=security["status"],
                av_scan=security["avScan"],
                pickle_import_scan=security["pickleImportScan"],
            )
        self.security = security

        # backwards compatibility
        self.rfilename = self.path
        self.lastCommit = self.last_commit


@dataclass
class RepoFolder:
    """
    Contains information about a folder on the Hub.

    Attributes:
        path (str):
            folder path relative to the repo root.
        tree_id (`str`):
            The folder's git OID.
        last_commit (`LastCommitInfo`, *optional*):
            The folder's last commit metadata. Only defined if [`list_repo_tree`] and [`get_paths_info`]
            are called with `expand=True`.
    """

    path: str
    tree_id: str
    last_commit: LastCommitInfo | None = None

    def __init__(self, **kwargs):
        self.path = kwargs.pop("path")
        self.tree_id = kwargs.pop("oid")
        last_commit = kwargs.pop("lastCommit", None) or kwargs.pop("last_commit", None)
        if last_commit is not None:
            last_commit = LastCommitInfo(
                oid=last_commit["id"], title=last_commit["title"], date=parse_datetime(last_commit["date"])
            )
        self.last_commit = last_commit


@dataclass
class InferenceProviderMapping:
    provider: PROVIDER_T  # Provider name
    hf_model_id: str  # ID of the model on the Hugging Face Hub
    provider_id: str  # ID of the model on the provider's side
    status: Literal["error", "live", "staging"]
    task: str

    adapter: str | None = None
    adapter_weights_path: str | None = None
    type: Literal["single-model", "tag-filter"] | None = None

    def __init__(self, **kwargs):
        self.provider = kwargs.pop("provider")
        self.hf_model_id = kwargs.pop("hf_model_id")
        self.provider_id = kwargs.pop("providerId")
        self.status = kwargs.pop("status")
        self.task = kwargs.pop("task")

        self.adapter = kwargs.pop("adapter", None)
        self.adapter_weights_path = kwargs.pop("adapterWeightsPath", None)
        self.type = kwargs.pop("type", None)
        self.__dict__.update(**kwargs)


@dataclass
class ModelInfo:
    """
    Contains information about a model on the Hub. This object is returned by [`model_info`] and [`list_models`].

    > [!TIP]
    > Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
    > In general, the more specific the query, the more information is returned. On the contrary, when listing models
    > using [`list_models`] only a subset of the attributes are returned.

    Attributes:
        id (`str`):
            ID of model.
        author (`str`, *optional*):
            Author of the model.
        base_models (`list[str]`, *optional*):
            List of base models this model is derived from.
        card_data (`ModelCardData`, *optional*):
            Model Card Metadata  as a [`huggingface_hub.repocard_data.ModelCardData`] object.
        children_model_count (`int`, *optional*):
            Number of children models derived from this model.
        config (`dict`, *optional*):
            Model configuration.
        created_at (`datetime`, *optional*):
            Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`,
            corresponding to the date when we began to store creation dates.
        disabled (`bool`, *optional*):
            Is the repo disabled.
        downloads (`int`):
            Number of downloads of the model over the last 30 days.
        downloads_all_time (`int`):
            Cumulated number of downloads of the model since its creation.
        eval_results (`list[EvalResultEntry]`, *optional*):
            Model's evaluation results.
        gated (`Literal["auto", "manual", False]`, *optional*):
            Is the repo gated.
            If so, whether there is manual or automatic approval.
        gguf (`dict`, *optional*):
            GGUF information of the model.
        inference (`Literal["warm"]`, *optional*):
            Status of the model on Inference Providers. Warm if the model is served by at least one provider.
        inference_provider_mapping (`list[InferenceProviderMapping]`, *optional*):
            A list of [`InferenceProviderMapping`] ordered after the user's provider order.
        last_modified (`datetime`, *optional*):
            Date of last commit to the repo.
        library_name (`str`, *optional*):
            Library associated with the model.
        likes (`int`):
            Number of likes of the model.
        mask_token (`str`, *optional*):
            Mask token used by the model.
        model_index (`dict`, *optional*):
            Model index for evaluation.
        pipeline_tag (`str`, *optional*):
            Pipeline tag associated with the model.
        private (`bool`):
            Is the repo private.
        resource_group (`dict`, *optional*):
            Resource group information for the model.
        safetensors (`SafeTensorsInfo`, *optional*):
            Model's safetensors information.
        security_repo_status (`dict`, *optional*):
            Model's security scan status.
        sha (`str`, *optional*):
            Repo SHA at this particular revision.
        siblings (`list[RepoSibling]`):
            List of [`huggingface_hub.hf_api.RepoSibling`] objects that constitute the model.
        spaces (`list[str]`, *optional*):
            List of spaces using the model.
        tags (`list[str]`):
            List of tags of the model. Compared to `card_data.tags`, contains extra tags computed by the Hub
            (e.g. supported libraries, model's arXiv).
        transformers_info (`TransformersInfo`, *optional*):
            Transformers-specific info (auto class, processor, etc.) associated with the model.
        trending_score (`int`, *optional*):
            Trending score of the model.
        used_storage (`int`, *optional*):
            Size in bytes of the model on the Hub.
        hash_algorithm (`Literal["sha1", "sha256"]`, *optional*):
            Object format of the model's git repository, which sets the length of its commit and blob OIDs.
        storage_version (`int`, *optional*):
            Storage backend version of the model on the Hub (e.g. `2` for Xet V2 repositories).
        widget_data (`Any`, *optional*):
            Widget data associated with the model.
    """

    id: str
    author: str | None
    base_models: list[str] | None
    card_data: ModelCardData | None
    children_model_count: int | None
    config: dict | None
    created_at: datetime | None
    disabled: bool | None
    downloads: int | None
    downloads_all_time: int | None
    eval_results: list[EvalResultEntry] | None
    gated: Literal["auto", "manual", False] | None
    gguf: dict | None
    inference: Literal["warm"] | None
    inference_provider_mapping: list[InferenceProviderMapping] | None
    last_modified: datetime | None
    library_name: str | None
    likes: int | None
    mask_token: str | None
    model_index: dict | None
    pipeline_tag: str | None
    private: bool | None
    resource_group: dict | None
    safetensors: SafeTensorsInfo | None
    security_repo_status: dict | None
    sha: str | None
    siblings: list[RepoSibling] | None
    spaces: list[str] | None
    tags: list[str] | None
    transformers_info: TransformersInfo | None
    trending_score: int | None
    used_storage: int | None
    hash_algorithm: Literal["sha1", "sha256"] | None
    storage_version: int | None
    widget_data: Any | None

    def __init__(self, **kwargs):
        self.id = kwargs.pop("id")
        self.author = kwargs.pop("author", None)
        self.sha = kwargs.pop("sha", None)
        last_modified = kwargs.pop("lastModified", None) or kwargs.pop("last_modified", None)
        self.last_modified = parse_datetime(last_modified) if last_modified else None
        created_at = kwargs.pop("createdAt", None) or kwargs.pop("created_at", None)
        self.created_at = parse_datetime(created_at) if created_at else None
        self.private = kwargs.pop("private", None)
        self.gated = kwargs.pop("gated", None)
        self.disabled = kwargs.pop("disabled", None)
        self.downloads = kwargs.pop("downloads", None)
        self.downloads_all_time = kwargs.pop("downloadsAllTime", None)
        self.likes = kwargs.pop("likes", None)
        self.library_name = kwargs.pop("library_name", None)
        self.gguf = kwargs.pop("gguf", None)

        self.inference = kwargs.pop("inference", None)

        # little hack to simplify Inference Providers logic and make it backward and forward compatible
        # right now, API returns a dict on model_info and a list on list_models. Let's harmonize to list.
        mapping = kwargs.pop("inferenceProviderMapping", None)
        if isinstance(mapping, list):
            self.inference_provider_mapping = [
                InferenceProviderMapping(**{**value, "hf_model_id": self.id}) for value in mapping
            ]
        elif isinstance(mapping, dict):
            self.inference_provider_mapping = [
                InferenceProviderMapping(**{**value, "hf_model_id": self.id, "provider": provider})
                for provider, value in mapping.items()
            ]
        elif mapping is None:
            self.inference_provider_mapping = None
        else:
            raise ValueError(
                f"Unexpected type for `inferenceProviderMapping`. Expecting `dict` or `list`. Got {mapping}."
            )

        self.tags = kwargs.pop("tags", None)
        self.pipeline_tag = kwargs.pop("pipeline_tag", None)
        self.mask_token = kwargs.pop("mask_token", None)
        self.trending_score = kwargs.pop("trendingScore", None)
        self.used_storage = kwargs.pop("usedStorage", None)
        self.hash_algorithm = kwargs.pop("hashAlgorithm", None)
        self.storage_version = kwargs.pop("storageVersion", None)

        card_data = kwargs.pop("cardData", None) or kwargs.pop("card_data", None)
        self.card_data = (
            ModelCardData(**card_data, ignore_metadata_errors=True) if isinstance(card_data, dict) else card_data
        )

        self.widget_data = kwargs.pop("widgetData", None)
        self.model_index = kwargs.pop("model-index", None) or kwargs.pop("model_index", None)
        self.config = kwargs.pop("config", None)
        transformers_info = kwargs.pop("transformersInfo", None) or kwargs.pop("transformers_info", None)
        self.transformers_info = TransformersInfo(**transformers_info) if transformers_info else None
        siblings = kwargs.pop("siblings", None)
        self.siblings = (
            [
                RepoSibling(
                    rfilename=sibling["rfilename"],
                    size=sibling.get("size"),
                    blob_id=sibling.get("blobId"),
                    lfs=(
                        BlobLfsInfo(
                            size=sibling["lfs"]["size"],
                            sha256=sibling["lfs"]["sha256"],
                            pointer_size=sibling["lfs"]["pointerSize"],
                        )
                        if sibling.get("lfs")
                        else None
                    ),
                )
                for sibling in siblings
            ]
            if siblings is not None
            else None
        )
        self.spaces = kwargs.pop("spaces", None)
        safetensors = kwargs.pop("safetensors", None)
        self.safetensors = (
            SafeTensorsInfo(
                parameters=safetensors["parameters"],
                total=safetensors["total"],
                total_file_size=safetensors.get("totalFileSize"),
            )
            if safetensors
            else None
        )
        self.security_repo_status = kwargs.pop("securityRepoStatus", None)
        eval_results = kwargs.pop("evalResults", None)
        self.eval_results = parse_eval_result_entries(eval_results) if eval_results else None
        self.base_models = kwargs.pop("baseModels", None)
        self.children_model_count = kwargs.pop("childrenModelCount", None)
        self.resource_group = kwargs.pop("resourceGroup", None)
        # backwards compatibility
        self.lastModified = self.last_modified
        self.cardData = self.card_data
        self.transformersInfo = self.transformers_info
        self.__dict__.update(**kwargs)


@dataclass
class DatasetInfo:
    """
    Contains information about a dataset on the Hub. This object is returned by [`dataset_info`] and [`list_datasets`].

    > [!TIP]
    > Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
    > In general, the more specific the query, the more information is returned. On the contrary, when listing datasets
    > using [`list_datasets`] only a subset of the attributes are returned.

    Attributes:
        id (`str`):
            ID of dataset.
        author (`str`):
            Author of the dataset.
        card_data (`DatasetCardData`, *optional*):
            Dataset Card Metadata  as a [`huggingface_hub.repocard_data.DatasetCardData`] object.
        citation (`str`, *optional*):
            Citation information for the dataset.
        created_at (`datetime`, *optional*):
            Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`,
            corresponding to the date when we began to store creation dates.
        description (`str`, *optional*):
            Description of the dataset.
        disabled (`bool`, *optional*):
            Is the repo disabled.
        downloads (`int`):
            Number of downloads of the dataset over the last 30 days.
        downloads_all_time (`int`):
            Cumulated number of downloads of the dataset since its creation.
        gated (`Literal["auto", "manual", False]`, *optional*):
            Is the repo gated.
            If so, whether there is manual or automatic approval.
        last_modified (`datetime`, *optional*):
            Date of last commit to the repo.
        likes (`int`):
            Number of likes of the dataset.
        main_size (`int`, *optional*):
            Size in bytes of the main branch of the dataset.
        paperswithcode_id (`str`, *optional*):
            Papers with code ID of the dataset.
        private (`bool`):
            Is the repo private.
        resource_group (`dict`, *optional*):
            Resource group information for the dataset.
        sha (`str`):
            Repo SHA at this particular revision.
        siblings (`list[RepoSibling]`):
            List of [`huggingface_hub.hf_api.RepoSibling`] objects that constitute the dataset.
        tags (`list[str]`):
            List of tags of the dataset.
        trending_score (`int`, *optional*):
            Trending score of the dataset.
        used_storage (`int`, *optional*):
            Size in bytes of the dataset on the Hub.
        hash_algorithm (`Literal["sha1", "sha256"]`, *optional*):
            Object format of the dataset's git repository, which sets the length of its commit and blob OIDs.
        storage_version (`int`, *optional*):
            Storage backend version of the dataset on the Hub (e.g. `2` for Xet V2 repositories).
    """

    id: str
    author: str | None
    card_data: DatasetCardData | None
    citation: str | None
    created_at: datetime | None
    description: str | None
    disabled: bool | None
    downloads: int | None
    downloads_all_time: int | None
    gated: Literal["auto", "manual", False] | None
    last_modified: datetime | None
    likes: int | None
    main_size: int | None
    paperswithcode_id: str | None
    private: bool | None
    resource_group: dict | None
    sha: str | None
    siblings: list[RepoSibling] | None
    tags: list[str] | None
    trending_score: int | None
    used_storage: int | None
    hash_algorithm: Literal["sha1", "sha256"] | None
    storage_version: int | None

    def __init__(self, **kwargs):
        self.id = kwargs.pop("id")
        self.author = kwargs.pop("author", None)
        self.sha = kwargs.pop("sha", None)
        created_at = kwargs.pop("createdAt", None) or kwargs.pop("created_at", None)
        self.created_at = parse_datetime(created_at) if created_at else None
        last_modified = kwargs.pop("lastModified", None) or kwargs.pop("last_modified", None)
        self.last_modified = parse_datetime(last_modified) if last_modified else None
        self.private = kwargs.pop("private", None)
        self.gated = kwargs.pop("gated", None)
        self.disabled = kwargs.pop("disabled", None)
        self.downloads = kwargs.pop("downloads", None)
        self.downloads_all_time = kwargs.pop("downloadsAllTime", None)
        self.likes = kwargs.pop("likes", None)
        self.main_size = kwargs.pop("mainSize", None)
        self.paperswithcode_id = kwargs.pop("paperswithcode_id", None)
        self.tags = kwargs.pop("tags", None)
        self.trending_score = kwargs.pop("trendingScore", None)
        self.used_storage = kwargs.pop("usedStorage", None)
        self.hash_algorithm = kwargs.pop("hashAlgorithm", None)
        self.storage_version = kwargs.pop("storageVersion", None)

        card_data = kwargs.pop("cardData", None) or kwargs.pop("card_data", None)
        self.card_data = (
            DatasetCardData(**card_data, ignore_metadata_errors=True) if isinstance(card_data, dict) else card_data
        )
        siblings = kwargs.pop("siblings", None)
        self.siblings = (
            [
                RepoSibling(
                    rfilename=sibling["rfilename"],
                    size=sibling.get("size"),
                    blob_id=sibling.get("blobId"),
                    lfs=(
                        BlobLfsInfo(
                            size=sibling["lfs"]["size"],
                            sha256=sibling["lfs"]["sha256"],
                            pointer_size=sibling["lfs"]["pointerSize"],
                        )
                        if sibling.get("lfs")
                        else None
                    ),
                )
                for sibling in siblings
            ]
            if siblings is not None
            else None
        )
        self.citation = kwargs.pop("citation", None)
        self.description = kwargs.pop("description", None)
        self.resource_group = kwargs.pop("resourceGroup", None)
        # backwards compatibility
        self.lastModified = self.last_modified
        self.cardData = self.card_data
        self.__dict__.update(**kwargs)


@dataclass
class SpaceInfo:
    """
    Contains information about a Space on the Hub. This object is returned by [`space_info`] and [`list_spaces`].

    > [!TIP]
    > Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
    > In general, the more specific the query, the more information is returned. On the contrary, when listing spaces
    > using [`list_spaces`] only a subset of the attributes are returned.

    Attributes:
        id (`str`):
            ID of the Space.
        agent_instructions (`str`, *optional*):
            URL of the Space's `agents.md`, with instructions for agents on how to use the Space. Only returned for Gradio
            Spaces by [`space_info`] when no `expand` is passed.
        author (`str`, *optional*):
            Author of the Space.
        card_data (`SpaceCardData`, *optional*):
            Space Card Metadata  as a [`huggingface_hub.repocard_data.SpaceCardData`] object.
        created_at (`datetime`, *optional*):
            Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`,
            corresponding to the date when we began to store creation dates.
        datasets (`list[str]`, *optional*):
            List of datasets used by the Space.
        disabled (`bool`, *optional*):
            Is the Space disabled.
        gated (`Literal["auto", "manual", False]`, *optional*):
            Is the repo gated.
            If so, whether there is manual or automatic approval.
        host (`str`, *optional*):
            Host URL of the Space.
        last_modified (`datetime`, *optional*):
            Date of last commit to the repo.
        likes (`int`):
            Number of likes of the Space.
        models (`list[str]`, *optional*):
            List of models used by the Space.
        private (`bool`):
            Is the repo private.
        region (`Literal["us", "eu"]`, *optional*):
            Cloud region in which the Space is stored.
        resource_group (`dict`, *optional*):
            Resource group information for the Space.
        runtime (`SpaceRuntime`, *optional*):
            Space runtime information as a [`huggingface_hub.hf_api.SpaceRuntime`] object.
        sdk (`str`, *optional*):
            SDK used by the Space.
        sha (`str`, *optional*):
            Repo SHA at this particular revision.
        siblings (`list[RepoSibling]`):
            List of [`huggingface_hub.hf_api.RepoSibling`] objects that constitute the Space.
        subdomain (`str`, *optional*):
            Subdomain of the Space.
        tags (`list[str]`):
            List of tags of the Space.
        trending_score (`int`, *optional*):
            Trending score of the Space.
        used_storage (`int`, *optional*):
            Size in bytes of the Space on the Hub.
        hash_algorithm (`Literal["sha1", "sha256"]`, *optional*):
            Object format of the Space's git repository, which sets the length of its commit and blob OIDs.
        storage_version (`int`, *optional*):
            Storage backend version of the Space on the Hub (e.g. `2` for Xet V2 repositories).
        visibility (`Literal["public", "private", "protected"]`, *optional*):
            Visibility of the Space. Unlike `private`, this tells apart private and protected Spaces. Only available for Spaces (not models, datasets or buckets).
    """

    id: str
    agent_instructions: str | None
    author: str | None
    card_data: SpaceCardData | None
    created_at: datetime | None
    datasets: list[str] | None
    disabled: bool | None
    gated: Literal["auto", "manual", False] | None
    host: str | None
    last_modified: datetime | None
    likes: int | None
    models: list[str] | None
    private: bool | None
    region: REPO_REGIONS | None
    resource_group: dict | None
    runtime: SpaceRuntime | None
    sdk: str | None
    sha: str | None
    siblings: list[RepoSibling] | None
    subdomain: str | None
    tags: list[str] | None
    trending_score: int | None
    used_storage: int | None
    hash_algorithm: Literal["sha1", "sha256"] | None
    storage_version: int | None
    visibility: RepoVisibility_T | None

    def __init__(self, **kwargs):
        self.id = kwargs.pop("id")
        self.author = kwargs.pop("author", None)
        self.sha = kwargs.pop("sha", None)
        created_at = kwargs.pop("createdAt", None) or kwargs.pop("created_at", None)
        self.created_at = parse_datetime(created_at) if created_at else None
        last_modified = kwargs.pop("lastModified", None) or kwargs.pop("last_modified", None)
        self.last_modified = parse_datetime(last_modified) if last_modified else None
        self.private = kwargs.pop("private", None)
        self.visibility = kwargs.pop("visibility", None)
        self.gated = kwargs.pop("gated", None)
        self.disabled = kwargs.pop("disabled", None)
        self.host = kwargs.pop("host", None)
        self.subdomain = kwargs.pop("subdomain", None)
        self.likes = kwargs.pop("likes", None)
        self.sdk = kwargs.pop("sdk", None)
        self.tags = kwargs.pop("tags", None)
        self.trending_score = kwargs.pop("trendingScore", None)
        self.used_storage = kwargs.pop("usedStorage", None)
        self.hash_algorithm = kwargs.pop("hashAlgorithm", None)
        self.storage_version = kwargs.pop("storageVersion", None)
        card_data = kwargs.pop("cardData", None) or kwargs.pop("card_data", None)
        self.card_data = (
            SpaceCardData(**card_data, ignore_metadata_errors=True) if isinstance(card_data, dict) else card_data
        )
        siblings = kwargs.pop("siblings", None)
        self.siblings = (
            [
                RepoSibling(
                    rfilename=sibling["rfilename"],
                    size=sibling.get("size"),
                    blob_id=sibling.get("blobId"),
                    lfs=(
                        BlobLfsInfo(
                            size=sibling["lfs"]["size"],
                            sha256=sibling["lfs"]["sha256"],
                            pointer_size=sibling["lfs"]["pointerSize"],
                        )
                        if sibling.get("lfs")
                        else None
                    ),
                )
                for sibling in siblings
            ]
            if siblings is not None
            else None
        )
        runtime = kwargs.pop("runtime", None)
        self.runtime = SpaceRuntime(runtime) if runtime else None
        self.models = kwargs.pop("models", None)
        self.datasets = kwargs.pop("datasets", None)
        self.region = kwargs.pop("region", None)
        self.resource_group = kwargs.pop("resourceGroup", None)
        self.agent_instructions = kwargs.pop("agentInstructions", None)
        # backwards compatibility
        self.lastModified = self.last_modified
        self.cardData = self.card_data
        self.__dict__.update(**kwargs)


@dataclass
class KernelInfo:
    """
    Contains information about a kernel repo on the Hub. This object is returned by [`kernel_info`].

    Attributes:
        id (`str`):
            ID of the kernel repo.
        author (`str`, *optional*):
            Author of the kernel repo.
        downloads (`int`, *optional*):
            Number of downloads of the kernel repo over the last 30 days.
        gated (`Literal["auto", "manual", False]`, *optional*):
            Is the repo gated. If so, whether there is manual or automatic approval.
        last_modified (`datetime`, *optional*):
            Date of last commit to the repo.
        likes (`int`, *optional*):
            Number of likes of the kernel repo.
        private (`bool`, *optional*):
            Is the repo private.
        sha (`str`, *optional*):
            Repo SHA at this particular revision.
        hash_algorithm (`Literal["sha1", "sha256"]`, *optional*):
            Object format of the kernel's git repository, which sets the length of its commit and blob OIDs.
        storage_version (`int`, *optional*):
            Storage backend version of the kernel repo on the Hub (e.g. `2` for Xet V2 repositories).
    """

    id: str
    author: str | None
    downloads: int | None
    gated: Literal["auto", "manual", False] | None
    last_modified: datetime | None
    likes: int | None
    private: bool | None
    sha: str | None
    hash_algorithm: Literal["sha1", "sha256"] | None
    storage_version: int | None

    def __init__(self, **kwargs):
        self.id = kwargs.pop("id")
        self.author = kwargs.pop("author", None)
        self.downloads = kwargs.pop("downloads", None)
        self.gated = kwargs.pop("gated", None)
        last_modified = kwargs.pop("lastModified", None) or kwargs.pop("last_modified", None)
        self.last_modified = parse_datetime(last_modified) if last_modified else None
        self.likes = kwargs.pop("likes", None)
        self.private = kwargs.pop("private", None)
        self.sha = kwargs.pop("sha", None)
        self.hash_algorithm = kwargs.pop("hashAlgorithm", None)
        self.storage_version = kwargs.pop("storageVersion", None)

        # future compatibility
        self.__dict__.update(**kwargs)


@dataclass
class CollectionItem:
    """
    Contains information about an item of a Collection (model, dataset, Space, paper, collection or bucket).

    Attributes:
        item_object_id (`str`):
            Unique ID of the item in the collection.
        item_id (`str`):
            ID of the underlying object on the Hub. Can be either a repo_id, a paper id, a collection slug
            or a bucket id.
            e.g. `"jbilcke-hf/ai-comic-factory"`, `"2307.09288"`, `"celinah/cerebras-function-calling-682607169c35fbfa98b30b9a"`.
        item_type (`str`):
            Type of the underlying object. Can be one of `"model"`, `"dataset"`, `"space"`, `"paper"`, `"collection"`
            or `"bucket"`.
        position (`int`):
            Position of the item in the collection.
        note (`str`, *optional*):
            Note associated with the item, as plain text.
    """

    item_object_id: str  # id in database
    item_id: str  # repo_id or paper id
    item_type: str
    position: int
    note: str | None = None

    def __init__(
        self,
        _id: str,
        id: str,
        type: CollectionItemType_T,
        position: int,
        note: dict | None = None,
        **kwargs,
    ) -> None:
        self.item_object_id: str = _id  # id in database
        self.item_id: str = id  # repo_id or paper id
        # if the item is a collection, override item_id with the slug
        slug = kwargs.get("slug")
        if slug is not None:
            self.item_id = slug  # collection slug
        self.item_type: CollectionItemType_T = type
        self.position: int = position
        note_text = note.get("text") if note is not None else None
        self.note = note_text if isinstance(note_text, str) else None


@dataclass
class Collection:
    """
    Contains information about a Collection on the Hub.

    Attributes:
        slug (`str`):
            Slug of the collection. E.g. `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
        title (`str`):
            Title of the collection. E.g. `"Recent models"`.
        owner (`str`):
            Owner of the collection. E.g. `"TheBloke"`.
        items (`list[CollectionItem]`):
            List of items in the collection.
        last_updated (`datetime`):
            Date of the last update of the collection.
        position (`int`):
            Position of the collection in the list of collections of the owner.
        private (`bool`):
            Whether the collection is private or not.
        theme (`str`):
            Theme of the collection. E.g. `"green"`.
        upvotes (`int`):
            Number of upvotes of the collection.
        description (`str`, *optional*):
            Description of the collection, as plain text.
        url (`str`):
            (property) URL of the collection on the Hub.
    """

    slug: str
    title: str
    owner: str
    items: list[CollectionItem]
    last_updated: datetime
    position: int
    private: bool
    theme: str
    upvotes: int
    description: str | None = None

    def __init__(self, **kwargs) -> None:
        self.slug = kwargs.pop("slug")
        self.title = kwargs.pop("title")
        self.owner = kwargs.pop("owner")
        self.items = [CollectionItem(**item) for item in kwargs.pop("items")]
        self.last_updated = parse_datetime(kwargs.pop("lastUpdated"))
        self.position = kwargs.pop("position")
        self.private = kwargs.pop("private")
        self.theme = kwargs.pop("theme")
        self.upvotes = kwargs.pop("upvotes")
        self.description = kwargs.pop("description", None)
        endpoint = kwargs.pop("endpoint", None)
        if endpoint is None:
            endpoint = constants.ENDPOINT
        self._url = f"{endpoint}/collections/{self.slug}"

    @property
    def url(self) -> str:
        """Returns the URL of the collection on the Hub."""
        return self._url


@dataclass
class GitRefInfo:
    """
    Contains information about a git reference for a repo on the Hub.

    Attributes:
        name (`str`):
            Name of the reference (e.g. tag name or branch name).
        ref (`str`):
            Full git ref on the Hub (e.g. `"refs/heads/main"` or `"refs/tags/v1.0"`).
        target_commit (`str`):
            OID of the target commit for the ref (e.g. `"e7da7f221d5bf496a48136c0cd264e630fe9fcc8"`)
    """

    name: str
    ref: str
    target_commit: str


@dataclass
class GitRefs:
    """
    Contains information about all git references for a repo on the Hub.

    Object is returned by [`list_repo_refs`].

    Attributes:
        branches (`list[GitRefInfo]`):
            A list of [`GitRefInfo`] containing information about branches on the repo.
        converts (`list[GitRefInfo]`):
            A list of [`GitRefInfo`] containing information about "convert" refs on the repo.
            Converts are refs used (internally) to push preprocessed data in Dataset repos.
        tags (`list[GitRefInfo]`):
            A list of [`GitRefInfo`] containing information about tags on the repo.
        pull_requests (`list[GitRefInfo]`, *optional*):
            A list of [`GitRefInfo`] containing information about pull requests on the repo.
            Only returned if `include_prs=True` is set.
    """

    branches: list[GitRefInfo]
    converts: list[GitRefInfo]
    tags: list[GitRefInfo]
    pull_requests: list[GitRefInfo] | None = None


@dataclass
class GitCommitInfo:
    """
    Contains information about a git commit for a repo on the Hub. Check out [`list_repo_commits`] for more details.

    Attributes:
        commit_id (`str`):
            OID of the commit (e.g. `"e7da7f221d5bf496a48136c0cd264e630fe9fcc8"`)
        authors (`list[str]`):
            List of authors of the commit.
        created_at (`datetime`):
            Datetime when the commit was created.
        title (`str`):
            Title of the commit. This is a free-text value entered by the authors.
        message (`str`):
            Description of the commit. This is a free-text value entered by the authors.
        formatted_title (`str`):
            Title of the commit formatted as HTML. Only returned if `formatted=True` is set.
        formatted_message (`str`):
            Description of the commit formatted as HTML. Only returned if `formatted=True` is set.
    """

    commit_id: str

    authors: list[str]
    created_at: datetime
    title: str
    message: str

    formatted_title: str | None
    formatted_message: str | None


@dataclass
class UserLikes:
    """
    Contains information about a user likes on the Hub.

    Attributes:
        user (`str`):
            Name of the user for which we fetched the likes.
        total (`int`):
            Total number of likes.
        datasets (`list[str]`):
            List of datasets liked by the user (as repo_ids).
        kernels (`list[str]`):
            List of kernels liked by the user (as repo_ids).
        models (`list[str]`):
            List of models liked by the user (as repo_ids).
        spaces (`list[str]`):
            List of spaces liked by the user (as repo_ids).
    """

    # Metadata
    user: str
    total: int

    # User likes
    datasets: list[str]
    kernels: list[str]
    models: list[str]
    spaces: list[str]


@dataclass
class RepoStorageInfo:
    """
    Contains storage information about a repository on the Hub.

    Returned by [`list_user_repos`].

    Attributes:
        id (`str`):
            ID of the repo (e.g. `username/repo-name`).
        type (`str`):
            Type of the repo (`model`, `dataset`, `space`, or `bucket`).
        updated_at (`datetime`):
            Last update time of the repo.
        visibility (`str`):
            Visibility of the repo (`public` or `private`).
        storage (`int`):
            Storage used by the repo in bytes.
        storage_percent (`float`):
            Percentage of the namespace's total storage used by this repo.
    """

    id: str
    type: str
    updated_at: datetime
    visibility: str
    storage: int
    storage_percent: float

    def __init__(self, **kwargs: Any) -> None:
        self.id = kwargs["id"]
        self.type = kwargs["type"]
        self.updated_at = parse_datetime(kwargs["updatedAt"])
        self.visibility = kwargs["visibility"]
        self.storage = kwargs["storage"]
        self.storage_percent = kwargs.get("storagePercent") or 0


@dataclass
class CreditBalance:
    """
    Contains information about one credit balance of a user or an organization.

    Part of [`CreditsInfo`].

    Attributes:
        type (`str`):
            Type of credits: `"included"` (e.g. monthly credits of a PRO subscription), `"purchased"` or `"granted"`.
        balance_usd (`float`):
            Remaining credits, in USD.
        name (`str`, *optional*):
            Name of the balance, if any.
        expires_at (`datetime`, *optional*):
            Expiration date of the credits, if any.
    """

    type: Literal["included", "purchased", "granted"]
    balance_usd: float
    name: str | None = None
    expires_at: datetime | None = None

    def __init__(self, **kwargs: Any) -> None:
        self.type = kwargs["type"]
        self.balance_usd = kwargs["balanceUsd"]
        self.name = kwargs.get("name")
        self.expires_at = parse_datetime(expires_at) if (expires_at := kwargs.get("expiresAt")) else None


@dataclass
class CreditsInfo:
    """
    Contains information about the credits of a user or an organization.

    Returned by [`HfApi.get_credits`].

    Attributes:
        balance_usd (`float`):
            Total remaining credits, in USD.
        billing_mode (`str`):
            Billing mode of the account: `"prepaid"` or `"postpaid"`.
        balances (`list[CreditBalance]`):
            Detail of the credit balances.
    """

    balance_usd: float
    billing_mode: Literal["prepaid", "postpaid"]
    balances: list[CreditBalance]

    def __init__(self, **kwargs: Any) -> None:
        self.balance_usd = kwargs["balanceUsd"]
        self.billing_mode = kwargs["billingMode"]
        self.balances = [CreditBalance(**balance) for balance in kwargs.get("balances", [])]


@dataclass
class CreditsPurchaseLink:
    """
    Contains a link to purchase credits.

    Returned by [`HfApi.create_credits_purchase_link`].

    Attributes:
        url (`str`):
            URL to open in a browser to confirm the purchase. Nothing is charged until the purchase is confirmed.
    """

    url: str

    def __init__(self, **kwargs: Any) -> None:
        self.url = kwargs["url"]


@dataclass
class ResourceGroup:
    """
    Contains information about a resource group of an organization.

    See the [Hub documentation](https://huggingface.co/docs/hub/security-resource-groups) for more details.

    Returned by [`list_resource_groups`], [`get_resource_group`], [`create_resource_group`] and
    [`update_resource_group`].

    Attributes:
        id (`str`):
            ID of the resource group, as a 24-character hexadecimal string.
        name (`str`):
            Name of the resource group.
        description (`str`, *optional*):
            Description of the resource group.
        auto_join (`dict`, *optional*):
            Auto-join setting of the group, e.g. `{"enabled": True, "role": "read", "scope": "all"}`.
        spend_limits (`dict[str, int]`):
            Spend limits of the group, in cents, keyed by `"total"`, `"inferenceProviders"`, `"spaces"`, `"jobs"`
            and `"endpoints"`. Missing keys have no limit.
        users (`list[dict]`):
            Members of the group, with their role.
        resources (`list[dict]`):
            Items assigned to the group (repos, collections, blog posts, jobs).
    """

    id: str
    name: str
    description: str | None
    auto_join: dict | None
    spend_limits: dict[str, int]
    users: list[dict]
    resources: list[dict]

    def __init__(self, **kwargs: Any) -> None:
        self.id = kwargs.pop("id")
        self.name = kwargs.pop("name")
        self.description = kwargs.pop("description", None)
        self.auto_join = kwargs.pop("autoJoin", None)
        self.spend_limits = kwargs.pop("spendLimits", None) or {}
        self.users = kwargs.pop("users", None) or []
        self.resources = kwargs.pop("resources", None) or []

        # forward compatibility
        self.__dict__.update(**kwargs)


@dataclass
class Organization:
    """
    Contains information about an organization on the Hub.

    Attributes:
        avatar_url (`str`):
            URL of the organization's avatar.
        name (`str`):
            Name of the organization on the Hub (unique).
        fullname (`str`):
            Organization's full name.
        details (`str`, *optional*):
            Organization's description.
        is_verified (`bool`, *optional*):
            Whether the organization is verified.
        is_following (`bool`, *optional*):
            Whether the authenticated user follows this organization.
        num_users (`int`, *optional*):
            Number of members in the organization.
        num_models (`int`, *optional*):
            Number of models owned by the organization.
        num_spaces (`int`, *optional*):
            Number of Spaces owned by the organization.
        num_datasets (`int`, *optional*):
            Number of datasets owned by the organization.
        num_followers (`int`, *optional*):
            Number of followers of the organization.
        num_papers (`int`, *optional*):
            Number of papers authored by the organization.
        plan (`str`, *optional*):
            The organization's plan (e.g., "enterprise", "team").
    """

    avatar_url: str
    name: str
    fullname: str
    details: str | None = None
    is_verified: bool | None = None
    is_following: bool | None = None
    num_users: int | None = None
    num_models: int | None = None
    num_spaces: int | None = None
    num_datasets: int | None = None
    num_followers: int | None = None
    num_papers: int | None = None
    plan: str | None = None

    def __init__(self, **kwargs) -> None:
        self.avatar_url = kwargs.pop("avatarUrl", "")
        self.name = kwargs.pop("name", "")
        self.fullname = kwargs.pop("fullname", "")
        self.details = kwargs.pop("details", None)
        self.is_verified = kwargs.pop("isVerified", None)
        self.is_following = kwargs.pop("isFollowing", None)
        self.num_users = kwargs.pop("numUsers", None)
        self.num_models = kwargs.pop("numModels", None)
        self.num_spaces = kwargs.pop("numSpaces", None)
        self.num_datasets = kwargs.pop("numDatasets", None)
        self.num_followers = kwargs.pop("numFollowers", None)
        self.num_papers = kwargs.pop("numPapers", None)
        self.plan = kwargs.pop("plan", None)

        # forward compatibility
        self.__dict__.update(**kwargs)


@dataclass
class User:
    """
    Contains information about a user on the Hub.

    Attributes:
        username (`str`):
            Name of the user on the Hub (unique).
        fullname (`str`):
            User's full name.
        avatar_url (`str`):
            URL of the user's avatar.
        details (`str`, *optional*):
            User's details.
        is_following (`bool`, *optional*):
            Whether the authenticated user is following this user.
        is_pro (`bool`, *optional*):
            Whether the user is a pro user.
        num_models (`int`, *optional*):
            Number of models created by the user.
        num_datasets (`int`, *optional*):
            Number of datasets created by the user.
        num_spaces (`int`, *optional*):
            Number of spaces created by the user.
        num_discussions (`int`, *optional*):
            Number of discussions initiated by the user.
        num_papers (`int`, *optional*):
            Number of papers authored by the user.
        num_upvotes (`int`, *optional*):
            Number of upvotes received by the user.
        num_likes (`int`, *optional*):
            Number of likes given by the user.
        num_following (`int`, *optional*):
            Number of users this user is following.
        num_followers (`int`, *optional*):
            Number of users following this user.
        orgs (list of [`Organization`]):
            List of organizations the user is part of.
    """

    # Metadata
    username: str
    fullname: str
    avatar_url: str
    details: str | None = None
    is_following: bool | None = None
    is_pro: bool | None = None
    num_models: int | None = None
    num_datasets: int | None = None
    num_spaces: int | None = None
    num_discussions: int | None = None
    num_papers: int | None = None
    num_upvotes: int | None = None
    num_likes: int | None = None
    num_following: int | None = None
    num_followers: int | None = None
    orgs: list[Organization] = field(default_factory=list)

    def __init__(self, **kwargs) -> None:
        self.username = kwargs.pop("user", "")
        self.fullname = kwargs.pop("fullname", "")
        self.avatar_url = kwargs.pop("avatarUrl", "")
        self.is_following = kwargs.pop("isFollowing", None)
        self.is_pro = kwargs.pop("isPro", None)
        self.details = kwargs.pop("details", None)
        self.num_models = kwargs.pop("numModels", None)
        self.num_datasets = kwargs.pop("numDatasets", None)
        self.num_spaces = kwargs.pop("numSpaces", None)
        self.num_discussions = kwargs.pop("numDiscussions", None)
        self.num_papers = kwargs.pop("numPapers", None)
        self.num_upvotes = kwargs.pop("numUpvotes", None)
        self.num_likes = kwargs.pop("numLikes", None)
        self.num_following = kwargs.pop("numFollowing", None)
        self.num_followers = kwargs.pop("numFollowers", None)
        self.user_type = kwargs.pop("type", None)
        self.orgs = [Organization(**org) for org in kwargs.pop("orgs", [])]

        # forward compatibility
        self.__dict__.update(**kwargs)


@dataclass
class PaperAuthor:
    """
    Contains information about a paper author on the Hub.

    Attributes:
        name (`str`):
            Name of the author.
        user (`User`, *optional*):
            Information about the author as a [`User`] object.
        status (`str`, *optional*):
            Status of the author on the Hub.
        status_last_changed_at (`datetime`, *optional*):
            Date when the status of the author changed.
        hidden (`bool`, *optional*):
            Whether the author is hidden on the Hub.
    """

    name: str
    user: User | None
    status: str | None
    status_last_changed_at: datetime | None
    hidden: bool | None

    def __init__(self, **kwargs) -> None:
        self.name = kwargs.pop("name", "")
        user = kwargs.pop("user", None)
        self.user = User(**user) if user else None
        self.status = kwargs.pop("status", None)
        status_last_changed_at = kwargs.pop("statusLastChangedAt", None)
        self.status_last_changed_at = parse_datetime(status_last_changed_at) if status_last_changed_at else None
        self.hidden = kwargs.pop("hidden", None)

        self.__dict__.update(**kwargs)


@dataclass
class PaperInfo:
    """
    Contains information about a paper on the Hub.

    Attributes:
        id (`str`):
            arXiv paper ID.
        authors (`list[PaperAuthor]`, *optional*):
            Authors of the paper.
        published_at (`datetime`, *optional*):
            Date paper published.
        title (`str`, *optional*):
            Title of the paper.
        summary (`str`, *optional*):
            Summary of the paper.
        upvotes (`int`, *optional*):
            Number of upvotes for the paper on the Hub.
        discussion_id (`str`, *optional*):
            Discussion ID for the paper on the Hub.
        source (`str`, *optional*):
            Source of the paper.
        comments (`int`, *optional*):
            Number of comments for the paper on the Hub.
        submitted_at (`datetime`, *optional*):
            Date paper appeared in daily papers on the Hub.
        submitted_by (`User`, *optional*):
            Information about who submitted the daily paper.
        ai_summary (`str`, *optional*):
            AI summary of the paper.
        ai_keywords (`list[str]`, *optional*):
            AI keywords of the paper.
        organization (`Organization`, *optional*):
            Information about the organization associated with the paper.
        project_page (`str`, *optional*):
            URL of the project page for the paper.
        github_repo (`str`, *optional*):
            URL of the GitHub repository for the paper.
        github_stars (`int`, *optional*):
            Number of stars of the GitHub repository for the paper.
        linked_models (`list[ModelInfo]`, *optional*):
            Models linked to the paper. Only returned by [`paper_info`].
        num_total_models (`int`, *optional*):
            Total number of models linked to the paper. Only returned by [`paper_info`].
        linked_datasets (`list[DatasetInfo]`, *optional*):
            Datasets linked to the paper. Only returned by [`paper_info`].
        num_total_datasets (`int`, *optional*):
            Total number of datasets linked to the paper. Only returned by [`paper_info`].
        linked_spaces (`list[SpaceInfo]`, *optional*):
            Spaces linked to the paper. Only returned by [`paper_info`].
    """

    id: str
    authors: list[PaperAuthor] | None
    published_at: datetime | None
    title: str | None
    summary: str | None
    upvotes: int | None
    discussion_id: str | None
    source: str | None
    comments: int | None
    submitted_at: datetime | None
    submitted_by: User | None
    ai_summary: str | None
    ai_keywords: list[str] | None
    organization: Organization | None
    project_page: str | None
    github_repo: str | None
    github_stars: int | None
    linked_models: list[ModelInfo] | None
    num_total_models: int | None
    linked_datasets: list[DatasetInfo] | None
    num_total_datasets: int | None
    linked_spaces: list[SpaceInfo] | None

    def __init__(self, **kwargs) -> None:
        paper = kwargs.pop("paper", {})
        self.id = kwargs.pop("id", None) or paper.pop("id", None)
        authors = paper.pop("authors", None) or kwargs.pop("authors", None)
        self.authors = [PaperAuthor(**author) for author in authors] if authors else None
        published_at = paper.pop("publishedAt", None) or kwargs.pop("publishedAt", None)
        self.published_at = parse_datetime(published_at) if published_at else None
        self.title = kwargs.pop("title", None)
        self.source = kwargs.pop("source", None)
        self.summary = paper.pop("summary", None) or kwargs.pop("summary", None)
        upvotes = paper.pop("upvotes", None)
        self.upvotes = upvotes if upvotes is not None else kwargs.pop("upvotes", None)
        self.discussion_id = paper.pop("discussionId", None) or kwargs.pop("discussionId", None)
        self.comments = kwargs.pop("numComments", 0)
        submitted_at = kwargs.pop("publishedAt", None) or kwargs.pop("submittedOnDailyAt", None)
        self.submitted_at = parse_datetime(submitted_at) if submitted_at else None
        submitted_by = kwargs.pop("submittedBy", None) or kwargs.pop("submittedOnDailyBy", None)
        self.submitted_by = User(**submitted_by) if submitted_by else None
        ai_summary = kwargs.pop("ai_summary", None)
        self.ai_summary = ai_summary if ai_summary is not None else paper.pop("ai_summary", None)
        ai_keywords = kwargs.pop("ai_keywords", None)
        self.ai_keywords = ai_keywords if ai_keywords is not None else paper.pop("ai_keywords", None)
        organization = kwargs.pop("organization", None)
        self.organization = Organization(**organization) if organization else None
        project_page = kwargs.pop("projectPage", None)
        self.project_page = project_page if project_page is not None else paper.pop("projectPage", None)
        github_repo = kwargs.pop("githubRepo", None)
        self.github_repo = github_repo if github_repo is not None else paper.pop("githubRepo", None)
        github_stars = kwargs.pop("githubStars", None)
        self.github_stars = github_stars if github_stars is not None else paper.pop("githubStars", None)
        linked_models = kwargs.pop("linkedModels", None)
        self.linked_models = [ModelInfo(**m) for m in linked_models] if linked_models is not None else None
        self.num_total_models = kwargs.pop("numTotalModels", None)
        linked_datasets = kwargs.pop("linkedDatasets", None)
        self.linked_datasets = [DatasetInfo(**d) for d in linked_datasets] if linked_datasets is not None else None
        self.num_total_datasets = kwargs.pop("numTotalDatasets", None)
        linked_spaces = kwargs.pop("linkedSpaces", None)
        self.linked_spaces = [SpaceInfo(**s) for s in linked_spaces] if linked_spaces is not None else None

        # forward compatibility
        self.__dict__.update(**kwargs)


@dataclass
class LFSFileInfo:
    """
    Contains information about a file stored as LFS on a repo on the Hub.

    Used in the context of listing and permanently deleting LFS files from a repo to free-up space.
    See [`list_lfs_files`] and [`permanently_delete_lfs_files`] for more details.

    Git LFS files are tracked using SHA-256 object IDs, rather than file paths, to optimize performance
    This approach is necessary because a single object can be referenced by multiple paths across different commits,
    making it impractical to search and resolve these connections. Check out [our documentation](https://huggingface.co/docs/hub/storage-limits#advanced-track-lfs-file-references)
    to learn how to know which filename(s) is(are) associated with each SHA.

    Attributes:
        file_oid (`str`):
            SHA-256 object ID of the file. This is the identifier to pass when permanently deleting the file.
        filename (`str`):
            Possible filename for the LFS object. See the note above for more information.
        oid (`str`):
            OID of the LFS object.
        pushed_at (`datetime`):
            Date the LFS object was pushed to the repo.
        ref (`str`, *optional*):
            Ref where the LFS object has been pushed (if any).
        size (`int`):
            Size of the LFS object.

    Example:
        ```py
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> lfs_files = api.list_lfs_files("username/my-cool-repo")

        # Filter files to delete based on a combination of `filename`, `pushed_at`, `ref` or `size`.
        # e.g. select only LFS files in the "checkpoints" folder
        >>> lfs_files_to_delete = (lfs_file for lfs_file in lfs_files if lfs_file.filename.startswith("checkpoints/"))

        # Permanently delete LFS files
        >>> api.permanently_delete_lfs_files("username/my-cool-repo", lfs_files_to_delete)
        ```
    """

    file_oid: str
    filename: str
    oid: str
    pushed_at: datetime
    ref: str | None
    size: int

    def __init__(self, **kwargs) -> None:
        self.file_oid = kwargs.pop("fileOid")
        self.filename = kwargs.pop("filename")
        self.oid = kwargs.pop("oid")
        self.pushed_at = parse_datetime(kwargs.pop("pushedAt"))
        self.ref = kwargs.pop("ref", None)
        self.size = kwargs.pop("size")

        # forward compatibility
        self.__dict__.update(**kwargs)


@dataclass
class DatasetLeaderboardEntry:
    """Contains information about a single entry in a dataset leaderboard on the Hub.

    A leaderboard ranks models based on their evaluation scores on a given benchmark dataset.
    This object is returned by [`get_dataset_leaderboard`]. To get evaluation results for a
    specific model across benchmarks, see [`ModelInfo.eval_results`] (via [`model_info`] with
    `expand=["evalResults"]`) and [`EvalResultEntry`].

    Attributes:
        rank (`int`):
            Rank of the model on the leaderboard (1-indexed).
        model_id (`str`):
            ID of the model (e.g. `"meta-llama/Llama-3-8b"`).
        value (`float`):
            Evaluation score value.
        filename (`str`):
            Name of the result file containing the evaluation data.
        verified (`bool`):
            Whether the result has been verified.
        source (`dict[str, Any]`, *optional*):
            Information about the source of the evaluation result. Contains keys like
            `"url"`, `"name"`, and `"isExternal"`. Not all entries have a source.
        author (`User` or `Organization`):
            The model author, parsed based on the `"type"` field in the API response.
        pull_request (`int`, *optional*):
            Pull request number associated with the leaderboard entry, if any.
        notes (`str`, *optional*):
            Notes associated with the leaderboard entry, if any.
    """

    rank: int
    model_id: str
    value: float
    filename: str
    verified: bool
    source: dict[str, Any] | None
    author: User | Organization
    pull_request: int | None = None
    notes: str | None = None

    def __init__(self, **kwargs) -> None:
        self.rank = kwargs.pop("rank")
        self.model_id = kwargs.pop("modelId")
        self.value = kwargs.pop("value")
        self.filename = kwargs.pop("filename")
        self.verified = kwargs.pop("verified")
        self.source = kwargs.pop("source", None)
        author_data = dict(kwargs.pop("author"))
        author_type = author_data.get("type")
        if author_type == "org":
            self.author = Organization(**author_data)
        else:
            author_data["user"] = author_data.pop("name", "")
            self.author = User(**author_data)
        self.pull_request = kwargs.pop("pullRequest", None)
        self.notes = kwargs.pop("notes", None)

        # forward compatibility
        self.__dict__.update(**kwargs)


def future_compatible(fn: CallableT) -> CallableT:
    """Wrap a method of `HfApi` to handle `run_as_future=True`.

    A method flagged as "future_compatible" will be called in a thread if `run_as_future=True` and return a
    `concurrent.futures.Future` instance. Otherwise, it will be called normally and return the result.
    """
    sig = inspect.signature(fn)
    args_params = list(sig.parameters)[1:]  # remove "self" from list

    @wraps(fn)
    def _inner(self, *args, **kwargs):
        # Get `run_as_future` value if provided (default to False)
        if "run_as_future" in kwargs:
            run_as_future = kwargs["run_as_future"]
            kwargs["run_as_future"] = False  # avoid recursion error
        else:
            run_as_future = False
            for param, value in zip(args_params, args):
                if param == "run_as_future":
                    run_as_future = value
                    break

        # Call the function in a thread if `run_as_future=True`
        if run_as_future:
            return self.run_as_future(fn, self, *args, **kwargs)

        # Otherwise, call the function normally
        return fn(self, *args, **kwargs)

    _inner.is_future_compatible = True  # type: ignore
    return _inner  # type: ignore


def _get_safetensors_metadata_size(size_bytes: bytes, filename: str, context_msg: str) -> int:
    """
    Parse and validate safetensors metadata size from the first 8 bytes.

    This is a shared helper function used by both remote and local safetensors parsing.

    Args:
        size_bytes: First 8 bytes of the safetensors file.
        filename: Filename for error messages.
        context_msg: Additional context for error messages.

    Returns:
        The metadata size as an integer.

    Raises:
        SafetensorsParsingError: If size_bytes is too short or metadata size exceeds limit.
    """
    if len(size_bytes) < 8:
        raise SafetensorsParsingError(
            f"Failed to parse safetensors header for '{filename}' ({context_msg}): file is too small to be a valid "
            "safetensors file."
        )

    metadata_size = struct.unpack("<Q", size_bytes[:8])[0]
    if metadata_size > constants.SAFETENSORS_MAX_HEADER_LENGTH:
        raise SafetensorsParsingError(
            f"Failed to parse safetensors header for '{filename}' ({context_msg}): safetensors header is too big. "
            f"Maximum supported size is {constants.SAFETENSORS_MAX_HEADER_LENGTH} bytes (got {metadata_size})."
        )

    return metadata_size


def _parse_safetensors_header(metadata_as_bytes: bytes, filename: str, context_msg: str) -> SafetensorsFileMetadata:
    """
    Parse safetensors metadata from raw header bytes.

    This is a shared helper function used by both remote and local safetensors parsing.

    Args:
        metadata_as_bytes: Raw bytes of the JSON metadata header (without the 8-byte size prefix).
        filename: Filename for error messages.
        context_msg: Additional context for error messages (e.g., repo info or local path).

    Returns:
        SafetensorsFileMetadata object.

    Raises:
        SafetensorsParsingError: If the header cannot be parsed.
    """
    # Parse json header
    try:
        metadata_as_dict = json.loads(metadata_as_bytes.decode(errors="ignore"))
    except json.JSONDecodeError as e:
        raise SafetensorsParsingError(
            f"Failed to parse safetensors header for '{filename}' ({context_msg}): header is not json-encoded string. "
            "Please make sure this is a correctly formatted safetensors file."
        ) from e
    return _safetensors_file_metadata_from_header(metadata_as_dict, filename, context_msg)


def _safetensors_file_metadata_from_header(
    metadata_as_dict: dict, filename: str, context_msg: str
) -> SafetensorsFileMetadata:
    """Build a [`SafetensorsFileMetadata`] from a safetensors header already decoded from JSON."""
    try:
        return SafetensorsFileMetadata(
            metadata=metadata_as_dict.get("__metadata__", {}),
            tensors={
                key: TensorInfo(
                    dtype=tensor["dtype"],
                    shape=tensor["shape"],
                    data_offsets=tuple(tensor["data_offsets"]),  # type: ignore
                )
                for key, tensor in metadata_as_dict.items()
                if key != "__metadata__"
            },
        )
    except (KeyError, IndexError) as e:
        raise SafetensorsParsingError(
            f"Failed to parse safetensors header for '{filename}' ({context_msg}): header format not recognized. "
            "Please make sure this is a correctly formatted safetensors file."
        ) from e


def _resource_group_repo_payload(repo: str) -> dict[str, str]:
    """Turn `"datasets/my-org/my-data"` into `{"type": "dataset", "name": "my-org/my-data"}` (no prefix: model)."""
    prefix, _, name = repo.partition("/")
    if name.count("/") == 1 and prefix.endswith("s") and prefix[:-1] in get_args(ResourceGroupRepoType_T):
        return {"type": prefix[:-1], "name": name}
    return {"type": constants.REPO_TYPE_MODEL, "name": repo}


class HfApi:
    """
    Client to interact with the Hugging Face Hub via HTTP.

    The client is initialized with some high-level settings used in all requests
    made to the Hub (HF endpoint, authentication, user agents...). Using the `HfApi`
    client is preferred but not mandatory as all of its public methods are exposed
    directly at the root of `huggingface_hub`.

    Args:
        endpoint (`str`, *optional*):
            Endpoint of the Hub. Defaults to <https://huggingface.co>.
        token (`bool` or `str`, *optional*):
            A valid user access token (string). Defaults to the locally saved
            token, which is the recommended method for authentication (see
            https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
            To disable authentication, pass `False`.
        library_name (`str`, *optional*):
            The name of the library that is making the HTTP request. Will be added to
            the user-agent header. Example: `"transformers"`.
        library_version (`str`, *optional*):
            The version of the library that is making the HTTP request. Will be added
            to the user-agent header. Example: `"4.24.0"`.
        user_agent (`str`, `dict`, *optional*):
            The user agent info in the form of a dictionary or a single string. It will
            be completed with information about the installed packages.
        headers (`dict`, *optional*):
            Additional headers to be sent with each request. Example: `{"X-My-Header": "value"}`.
            Headers passed here are taking precedence over the default headers.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        token: str | bool | None = None,
        library_name: str | None = None,
        library_version: str | None = None,
        user_agent: dict | str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.endpoint = endpoint if endpoint is not None else constants.ENDPOINT
        self.token = token
        self.library_name = library_name
        self.library_version = library_version
        self.user_agent = user_agent
        self.headers = headers
        self._thread_pool: ThreadPoolExecutor | None = None

        # /whoami-v2 is the only endpoint for which we may want to cache results
        self._whoami_cache: dict[str, dict] = {}

    def run_as_future(self, fn: Callable[..., R], *args, **kwargs) -> Future[R]:
        """
        Run a method in the background and return a Future instance.

        The main goal is to run methods without blocking the main thread (e.g. to push data during a training).
        Background jobs are queued to preserve order but are not ran in parallel. If you need to speed-up your scripts
        by parallelizing lots of call to the API, you must setup and use your own [ThreadPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor).

        Note: Most-used methods like [`upload_file`], [`upload_folder`] and [`create_commit`] have a `run_as_future: bool`
        argument to directly call them in the background. This is equivalent to calling `api.run_as_future(...)` on them
        but less verbose.

        Args:
            fn (`Callable`):
                The method to run in the background.
            *args, **kwargs:
                Arguments with which the method will be called.

        Return:
            `Future`: a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects) instance to
            get the result of the task.

        Example:
            ```py
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> future = api.run_as_future(api.whoami) # instant
            >>> future.done()
            False
            >>> future.result() # wait until complete and return result
            (...)
            >>> future.done()
            True
            ```
        """
        if self._thread_pool is None:
            self._thread_pool = ThreadPoolExecutor(max_workers=1)
        self._thread_pool
        return self._thread_pool.submit(fn, *args, **kwargs)

    @validate_hf_hub_args
    def whoami(self, token: bool | str | None = None, *, cache: bool = False) -> dict:
        """
        Call HF API to know "whoami".

        If passing `cache=True`, the result will be cached for subsequent calls for the duration of the Python process. This is useful if you plan to call
        `whoami` multiple times as this endpoint is heavily rate-limited for security reasons.

        Args:
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            cache (`bool`, *optional*):
                Whether to cache the result of the `whoami` call for subsequent calls.
                If an error occurs during the first call, it won't be cached.
                Defaults to `False`.
        """
        # Get the effective token using the helper function get_token
        token = self.token if token is None else token
        if token is False:
            raise ValueError("Cannot use `token=False` with `whoami` method as it requires authentication.")
        if token is True or token is None:
            token = get_token()
        if token is None:
            raise LocalTokenNotFoundError(
                "Token is required to call the /whoami-v2 endpoint, but no token found. You must provide a token or be logged in to "
                "Hugging Face with `hf auth login` or `huggingface_hub.login`. See https://huggingface.co/settings/tokens."
            )

        if cache and (cached_token := self._whoami_cache.get(token)):
            return cached_token

        # Call Hub
        output = self._inner_whoami(token=token)

        # Cache result and return
        if cache:
            self._whoami_cache[token] = output
        return output

    def _inner_whoami(self, token: str) -> dict:
        r = get_session().get(
            f"{self.endpoint}/api/whoami-v2",
            headers=self._build_hf_headers(token=token),
        )
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as e:
            if e.response.status_code == 401:
                error_message = "Invalid user token."
                # Check which token is the effective one and generate the error message accordingly
                if token == _get_token_from_google_colab():
                    error_message += " The token from Google Colab vault is invalid. Please update it from the UI."
                elif token == _get_token_from_environment():
                    error_message += (
                        " The token from HF_TOKEN environment variable is invalid. "
                        "Note that HF_TOKEN takes precedence over `hf auth login`."
                    )
                elif token == _get_token_from_file():
                    error_message += " The token stored is invalid. Please run `hf auth login` to set a new token."
                raise HfHubHTTPError(error_message, response=e.response) from e
            if e.response.status_code == 429:
                error_message = (
                    "You've hit the rate limit for the /whoami-v2 endpoint, which is intentionally strict for security reasons."
                    " If you're calling it often, consider caching the response with `whoami(..., cache=True)`."
                )
                raise HfHubHTTPError(error_message, response=e.response) from e
            raise
        return r.json()

    def get_model_tags(self) -> dict:
        """
        List all valid model tags as a nested namespace object
        """
        path = f"{self.endpoint}/api/models-tags-by-type"
        r = get_session().get(path)
        hf_raise_for_status(r)
        return r.json()

    def get_dataset_tags(self) -> dict:
        """
        List all valid dataset tags as a nested namespace object.
        """
        path = f"{self.endpoint}/api/datasets-tags-by-type"
        r = get_session().get(path)
        hf_raise_for_status(r)
        return r.json()

    @validate_hf_hub_args
    def list_models(
        self,
        *,
        # Search-query parameter
        filter: str | Iterable[str] | None = None,
        author: str | None = None,
        apps: str | list[str] | None = None,
        gated: bool | None = None,
        inference: Literal["warm"] | None = None,
        inference_provider: Literal["all"] | PROVIDER_T | list[PROVIDER_T] | None = None,
        trained_dataset: str | list[str] | None = None,
        search: str | None = None,
        pipeline_tag: str | None = None,
        num_parameters: str | None = None,
        emissions_thresholds: tuple[float, float] | None = None,
        # Sorting and pagination parameters
        sort: ModelSort_T | None = None,
        limit: int | None = None,
        # Additional data to fetch
        expand: list[ExpandModelProperty_T] | None = None,
        full: bool | None = None,
        cardData: bool = False,
        fetch_config: bool = False,
        token: bool | str | None = None,
    ) -> Iterable[ModelInfo]:
        """
        List models hosted on the Huggingface Hub, given some filters.

        Args:
            filter (`str` or `Iterable[str]`, *optional*):
                A string or list of string to filter models on the Hub.
                Models can be filtered by library, language, task, tags, and more.
            author (`str`, *optional*):
                A string which identify the author (user or organization) of the
                returned models.
            apps (`str` or `List`, *optional*):
                A string or list of strings to filter models on the Hub that
                support the specified apps. Example values include `"ollama"` or `["ollama", "vllm"]`.
            gated (`bool`, *optional*):
                A boolean to filter models on the Hub that are gated or not. By default, all models are returned.
                If `gated=True` is passed, only gated models are returned.
                If `gated=False` is passed, only non-gated models are returned.
            inference (`Literal["warm"]`, *optional*):
                If "warm", filter models on the Hub currently served by at least one provider.
            inference_provider (`Literal["all"]` or `str`, *optional*):
                A string to filter models on the Hub that are served by a specific provider.
                Pass `"all"` to get all models served by at least one provider.
            trained_dataset (`str` or `List`, *optional*):
                A string tag or a list of string tags of the trained dataset for a
                model on the Hub.
            search (`str`, *optional*):
                A string that will be contained in the returned model ids.
            pipeline_tag (`str`, *optional*):
                A string pipeline tag to filter models on the Hub by, such as `summarization`.
            num_parameters (`str`, *optional*):
                Filter models by parameter count. Accepts the same range syntax as the Hub UI and API, for example
                `"min:6B,max:128B"`, `"min:6B"` or `"max:128B"`.
            emissions_thresholds (`Tuple`, *optional*):
                A tuple of two ints or floats representing a minimum and maximum
                carbon footprint to filter the resulting models with in grams.
            sort (`ModelSort_T`, *optional*):
                The key with which to sort the resulting models. Possible values are "created_at", "downloads",
                "last_modified", "likes" and "trending_score".
            limit (`int`, *optional*):
                The limit on the number of models fetched. Leaving this option
                to `None` fetches all models.
            expand (`list[ExpandModelProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `full`, `cardData` or `fetch_config` are passed.
                Possible values are `"author"`, `"cardData"`, `"config"`, `"createdAt"`, `"disabled"`, `"downloads"`, `"downloadsAllTime"`, `"evalResults"`, `"gated"`, `"gguf"`, `"inference"`, `"inferenceProviderMapping"`, `"lastModified"`, `"library_name"`, `"likes"`, `"mask_token"`, `"model-index"`, `"pipeline_tag"`, `"private"`, `"safetensors"`, `"sha"`, `"siblings"`, `"spaces"`, `"tags"`, `"transformersInfo"`, `"trendingScore"`, `"widgetData"`, and `"resourceGroup"`.
            full (`bool`, *optional*):
                Whether to fetch all model data, including the `last_modified`,
                the `sha`, the files and the `tags`. This is set to `True` by
                default when using a filter.
            cardData (`bool`, *optional*):
                Whether to grab the metadata for the model as well. Can contain
                useful information such as carbon emissions, metrics, and
                datasets trained on.
            fetch_config (`bool`, *optional*):
                Whether to fetch the model configs as well. This is not included
                in `full` due to its size.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        Returns:
            `Iterable[ModelInfo]`: an iterable of [`huggingface_hub.hf_api.ModelInfo`] objects.

        Example:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()

        # List all models
        >>> api.list_models()

        # List text classification models
        >>> api.list_models(filter="text-classification")

        # List models from the KerasHub library
        >>> api.list_models(filter="keras-hub")

        # List models served by fal
        >>> api.list_models(inference_provider="fal-ai")

        # List models with "bert" in their name
        >>> api.list_models(search="bert")

        # List models with "bert" in their name and pushed by google
        >>> api.list_models(search="bert", author="google")

        # List models with 6B to 128B parameters
        >>> api.list_models(num_parameters="min:6B,max:128B", sort="likes")
        ```
        """
        if expand and (full or cardData or fetch_config):
            raise ValueError("`expand` cannot be used if `full`, `cardData` or `fetch_config` are passed.")

        if emissions_thresholds is not None and not cardData:
            raise ValueError("`emissions_thresholds` were passed without setting `cardData=True`.")

        path = f"{self.endpoint}/api/models"
        headers = self._build_hf_headers(token=token)
        params: dict[str, Any] = {}

        # Build the filter list
        filter_list: list[str] = []
        if filter:
            filter_list.extend([filter] if isinstance(filter, str) else filter)
        if trained_dataset:
            datasets = [trained_dataset] if isinstance(trained_dataset, str) else trained_dataset
            filter_list.extend(f"dataset:{d}" if not d.startswith("dataset:") else d for d in datasets)
        if len(filter_list) > 0:
            params["filter"] = filter_list

        # Handle other query params
        if author:
            params["author"] = author
        if apps:
            if isinstance(apps, str):
                apps = [apps]
            params["apps"] = apps
        if gated is not None:
            params["gated"] = gated
        if inference is not None:
            params["inference"] = inference
        if inference_provider is not None:
            params["inference_provider"] = inference_provider
        if pipeline_tag:
            params["pipeline_tag"] = pipeline_tag
        if num_parameters is not None:
            params["num_parameters"] = num_parameters
        if search:
            params["search"] = search
        if sort is not None:
            params["sort"] = (
                "lastModified"
                if sort == "last_modified"
                else "trendingScore"
                if sort == "trending_score"
                else "createdAt"
                if sort == "created_at"
                else sort
            )
        if limit is not None:
            params["limit"] = limit

        # Request additional data
        if full:
            params["full"] = True
        if fetch_config:
            params["config"] = True
        if cardData:
            params["cardData"] = True
        if expand:
            params["expand"] = expand

        # `items` is a generator
        items = paginate(path, params=params, headers=headers)
        if limit is not None:
            items = islice(items, limit)  # Do not iterate over all pages
        for item in items:
            if "siblings" not in item:
                item["siblings"] = None
            model_info = ModelInfo(**item)
            if emissions_thresholds is None or _is_emission_within_threshold(model_info, *emissions_thresholds):
                yield model_info

    @validate_hf_hub_args
    def list_datasets(
        self,
        *,
        # Search-query parameter
        filter: str | Iterable[str] | None = None,
        author: str | None = None,
        benchmark: Literal[True] | Literal["official"] | str | None = None,
        dataset_name: str | None = None,
        gated: bool | None = None,
        language_creators: str | list[str] | None = None,
        language: str | list[str] | None = None,
        multilinguality: str | list[str] | None = None,
        size_categories: str | list[str] | None = None,
        task_categories: str | list[str] | None = None,
        task_ids: str | list[str] | None = None,
        search: str | None = None,
        # Sorting and pagination parameters
        sort: DatasetSort_T | None = None,
        limit: int | None = None,
        # Additional data to fetch
        expand: list[ExpandDatasetProperty_T] | None = None,
        full: bool | None = None,
        token: bool | str | None = None,
    ) -> Iterable[DatasetInfo]:
        """
        List datasets hosted on the Huggingface Hub, given some filters.

        Args:
            filter (`str` or `Iterable[str]`, *optional*):
                A string or list of string to filter datasets on the hub.
            author (`str`, *optional*):
                A string which identify the author of the returned datasets.
            benchmark (`True`, `"official"`, `str`, *optional*):
                Filter datasets by benchmark. Can be `True` or `"official"` to return official benchmark datasets.
                For future-compatibility, can also be a string representing the benchmark name (currently only "official" is supported).
            dataset_name (`str`, *optional*):
                A string or list of strings that can be used to identify datasets on
                the Hub by its name, such as `SQAC` or `wikineural`
            gated (`bool`, *optional*):
                A boolean to filter datasets on the Hub that are gated or not. By default, all datasets are returned.
                If `gated=True` is passed, only gated datasets are returned.
                If `gated=False` is passed, only non-gated datasets are returned.
            language_creators (`str` or `List`, *optional*):
                A string or list of strings that can be used to identify datasets on
                the Hub with how the data was curated, such as `crowdsourced` or
                `machine_generated`.
            language (`str` or `List`, *optional*):
                A string or list of strings representing a two-character language to
                filter datasets by on the Hub.
            multilinguality (`str` or `List`, *optional*):
                A string or list of strings representing a filter for datasets that
                contain multiple languages.
            size_categories (`str` or `List`, *optional*):
                A string or list of strings that can be used to identify datasets on
                the Hub by the size of the dataset such as `100K<n<1M` or
                `1M<n<10M`.
            task_categories (`str` or `List`, *optional*):
                A string or list of strings that can be used to identify datasets on
                the Hub by the designed task, such as `audio_classification` or
                `named_entity_recognition`.
            task_ids (`str` or `List`, *optional*):
                A string or list of strings that can be used to identify datasets on
                the Hub by the specific task such as `speech_emotion_recognition` or
                `paraphrase`.
            search (`str`, *optional*):
                A string that will be contained in the returned datasets.
            sort (`DatasetSort_T`, *optional*):
                The key with which to sort the resulting datasets. Possible values are "created_at", "downloads",
                "last_modified", "likes" and "trending_score".
            limit (`int`, *optional*):
                The limit on the number of datasets fetched. Leaving this option
                to `None` fetches all datasets.
            expand (`list[ExpandDatasetProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `full` is passed.
                Possible values are `"author"`, `"cardData"`, `"citation"`, `"createdAt"`, `"disabled"`, `"description"`, `"downloads"`, `"downloadsAllTime"`, `"gated"`, `"lastModified"`, `"likes"`, `"mainSize"`, `"paperswithcode_id"`, `"private"`, `"siblings"`, `"sha"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"hashAlgorithm"`, `"storageVersion"`, and `"resourceGroup"`.
            full (`bool`, *optional*):
                Whether to fetch all dataset data, including the `last_modified`,
                the `card_data` and  the files. Can contain useful information such as the
                PapersWithCode ID.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[DatasetInfo]`: an iterable of [`huggingface_hub.hf_api.DatasetInfo`] objects.

        Example usage with the `filter` argument:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()

        # List all datasets
        >>> api.list_datasets()


        # List only the text classification datasets
        >>> api.list_datasets(filter="task_categories:text-classification")


        # List only the datasets in russian for language modeling
        >>> api.list_datasets(
        ...     filter=("language:ru", "task_ids:language-modeling")
        ... )

        # List FiftyOne datasets (identified by the tag "fiftyone" in dataset card)
        >>> api.list_datasets(filter="fiftyone")
        ```

        Example usage with the `search` argument:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()

        # List all datasets with "text" in their name
        >>> api.list_datasets(search="text")

        # List all datasets with "text" in their name made by google
        >>> api.list_datasets(search="text", author="google")
        ```
        """
        if expand and full:
            raise ValueError("`expand` cannot be used if `full` is passed.")

        path = f"{self.endpoint}/api/datasets"
        headers = self._build_hf_headers(token=token)
        params: dict[str, Any] = {}

        # Build `filter` list
        filter_list = []
        if filter is not None:
            if isinstance(filter, str):
                filter_list.append(filter)
            else:
                filter_list.extend(filter)
        for key, value in (
            ("language_creators", language_creators),
            ("language", language),
            ("multilinguality", multilinguality),
            ("size_categories", size_categories),
            ("task_categories", task_categories),
            ("task_ids", task_ids),
        ):
            if value:
                if isinstance(value, str):
                    value = [value]
                for value_item in value:
                    if not value_item.startswith(f"{key}:"):
                        data = f"{key}:{value_item}"
                    else:
                        data = value_item
                    filter_list.append(data)
        if benchmark is not None:
            if benchmark is True:  # alias for official benchmark
                benchmark = "official"
            filter_list.append(f"benchmark:{benchmark}")
        if len(filter_list) > 0:
            params["filter"] = filter_list

        # Handle other query params
        if author:
            params["author"] = author
        if gated is not None:
            params["gated"] = gated
        search_list = []
        if dataset_name:
            search_list.append(dataset_name)
        if search:
            search_list.append(search)
        if len(search_list) > 0:
            params["search"] = search_list
        if sort is not None:
            params["sort"] = (
                "lastModified"
                if sort == "last_modified"
                else "trendingScore"
                if sort == "trending_score"
                else "createdAt"
                if sort == "created_at"
                else sort
            )
        if limit is not None:
            params["limit"] = limit

        # Request additional data
        if expand:
            params["expand"] = expand
        if full:
            params["full"] = True

        items = paginate(path, params=params, headers=headers)
        if limit is not None:
            items = islice(items, limit)  # Do not iterate over all pages
        for item in items:
            if "siblings" not in item:
                item["siblings"] = None
            yield DatasetInfo(**item)

    @validate_hf_hub_args
    def list_dataset_parquet_files(
        self,
        repo_id: str,
        *,
        config: str | None = None,
        token: bool | str | None = None,
    ) -> list[DatasetParquetEntry]:
        """List parquet files available for a dataset on the Hub.

        All datasets hosted on the Hub are auto-converted to Parquet by the
        [Dataset Viewer](https://huggingface.co/docs/dataset-viewer/parquet).
        This method returns the list of parquet files with their URLs, configs,
        splits and sizes.

        Args:
            repo_id (`str`):
                The dataset repository ID (e.g. `"username/dataset-name"`).
            config (`str`, *optional*):
                Filter by a specific config/subset name. When provided, only
                parquet files for that config are returned.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[DatasetParquetEntry]`: a list of [`DatasetParquetEntry`] objects
            containing config, split, url and size for each parquet file.

        Example:
            ```python
            >>> from huggingface_hub import list_dataset_parquet_files
            >>> entries = list_dataset_parquet_files("lhoestq/demo1")
            >>> entries[0]
            DatasetParquetEntry(config='default', split='test', url='https://huggingface.co/...', size=4415)
            ```
        """

        from ._dataset_viewer import DatasetParquetEntry

        if self.endpoint != constants._HF_DEFAULT_ENDPOINT:
            raise ValueError(
                "The Dataset Viewer is only available on the Hugging Face Hub"
                f" (endpoint='{constants._HF_DEFAULT_ENDPOINT}'). It is not supported on"
                f" third-party endpoints. (endpoint={self.endpoint})"
            )

        url = f"{constants.DATASETS_SERVER_ENDPOINT}/parquet"
        params: dict[str, str] = {"dataset": repo_id}
        if config is not None:
            params["config"] = config
        response = get_session().get(url, params=params, headers=self._build_hf_headers(token=token))
        hf_raise_for_status(response)
        payload = response.json()

        return [
            DatasetParquetEntry(
                config=file_info["config"],
                split=file_info["split"],
                url=file_info["url"],
                size=file_info["size"],
            )
            for file_info in payload.get("parquet_files", [])
        ]

    @validate_hf_hub_args
    def list_spaces(
        self,
        *,
        # Search-query parameter
        filter: str | Iterable[str] | None = None,
        author: str | None = None,
        search: str | None = None,
        datasets: str | Iterable[str] | None = None,
        models: str | Iterable[str] | None = None,
        linked: bool = False,
        # Sorting and pagination parameters
        sort: SpaceSort_T | None = None,
        limit: int | None = None,
        # Additional data to fetch
        expand: list[ExpandSpaceProperty_T] | None = None,
        full: bool | None = None,
        token: bool | str | None = None,
    ) -> Iterable[SpaceInfo]:
        """
        List spaces hosted on the Huggingface Hub, given some filters.

        Args:
            filter (`str` or `Iterable`, *optional*):
                A string tag or list of tags that can be used to identify Spaces on the Hub.
            author (`str`, *optional*):
                A string which identify the author of the returned Spaces.
            search (`str`, *optional*):
                A string that will be contained in the returned Spaces.
            datasets (`str` or `Iterable`, *optional*):
                Whether to return Spaces that make use of a dataset.
                The name of a specific dataset can be passed as a string.
            models (`str` or `Iterable`, *optional*):
                Whether to return Spaces that make use of a model.
                The name of a specific model can be passed as a string.
            linked (`bool`, *optional*):
                Whether to return Spaces that make use of either a model or a dataset.
            sort (`SpaceSort_T`, *optional*):
                The key with which to sort the resulting spaces. Possible values are "created_at", "last_modified",
                "likes" and "trending_score".
            limit (`int`, *optional*):
                The limit on the number of Spaces fetched. Leaving this option
                to `None` fetches all Spaces.
            expand (`list[ExpandSpaceProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `full` is passed.
                Possible values are `"author"`, `"cardData"`, `"datasets"`, `"disabled"`, `"lastModified"`, `"createdAt"`, `"likes"`, `"models"`, `"private"`, `"region"`, `"runtime"`, `"sdk"`, `"siblings"`, `"sha"`, `"subdomain"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"visibility"`, `"hashAlgorithm"`, `"storageVersion"`, and `"resourceGroup"`.
            full (`bool`, *optional*):
                Whether to fetch all Spaces data, including the `last_modified`, `siblings`
                and `card_data` fields.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[SpaceInfo]`: an iterable of [`huggingface_hub.hf_api.SpaceInfo`] objects.
        """
        if expand and full:
            raise ValueError("`expand` cannot be used if `full` is passed.")

        path = f"{self.endpoint}/api/spaces"
        headers = self._build_hf_headers(token=token)
        params: dict[str, Any] = {}
        if filter is not None:
            params["filter"] = filter
        if author is not None:
            params["author"] = author
        if search is not None:
            params["search"] = search
        if sort is not None:
            params["sort"] = (
                "lastModified"
                if sort == "last_modified"
                else "trendingScore"
                if sort == "trending_score"
                else "createdAt"
                if sort == "created_at"
                else sort
            )
        if limit is not None:
            params["limit"] = limit
        if linked:
            params["linked"] = True
        if datasets is not None:
            params["datasets"] = datasets
        if models is not None:
            params["models"] = models

        # Request additional data
        if expand:
            params["expand"] = expand
        if full:
            params["full"] = True

        items = paginate(path, params=params, headers=headers)
        if limit is not None:
            items = islice(items, limit)  # Do not iterate over all pages
        for item in items:
            if "siblings" not in item:
                item["siblings"] = None
            yield SpaceInfo(**item)

    @validate_hf_hub_args
    def search_spaces(
        self,
        query: str,
        *,
        filter: str | Iterable[str] | None = None,
        sdk: str | list[str] | None = None,
        include_non_running: bool = False,
        token: bool | str | None = None,
    ) -> Iterable[SpaceSearchResult]:
        """Search Spaces on the Hub using semantic search.

        This endpoint uses semantic search (embedding-based) for multi-word queries
        and full-text search for single-word queries.

        Args:
            query (`str`):
                The search query string.
            filter (`str` or `Iterable[str]`, *optional*):
                A string tag or list of tags to filter by.
            sdk (`str` or `list[str]`, *optional*):
                Filter by SDK (e.g. `"gradio"`, `"docker"`, `"static"`).
            include_non_running (`bool`, *optional*):
                Whether to include non-running Spaces in results. Defaults to `False`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[SpaceSearchResult]`: an iterable of [`SpaceSearchResult`] objects.

        Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> results = list(api.search_spaces("generate image"))
            >>> results[0].id
            'mrfakename/Z-Image-Turbo'
            >>> results[0].ai_category
            'Image Generation'
            ```
        """
        path = f"{self.endpoint}/api/spaces/semantic-search"
        headers = self._build_hf_headers(token=token)
        params: dict[str, Any] = {"q": query}
        if filter is not None:
            params["filter"] = filter
        if sdk is not None:
            params["sdk"] = sdk
        if include_non_running:
            params["includeNonRunning"] = True

        r = get_session().get(path, headers=headers, params=params)
        hf_raise_for_status(r)
        for item in r.json():
            yield SpaceSearchResult(item)

    @validate_hf_hub_args
    def unlike(
        self,
        repo_id: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> None:
        """
        Unlike a given repo on the Hub (e.g. remove from favorite list).

        To prevent spam usage, it is not possible to `like` a repository from a script.

        See also [`list_liked_repos`].

        Args:
            repo_id (`str`):
                The repository to unlike. Example: `"user/my-cool-model"`.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if unliking a dataset or space, `None` or
                `"model"` if unliking a model. Default is `None`.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.

        Example:
        ```python
        >>> from huggingface_hub import list_liked_repos, unlike
        >>> "gpt2" in list_liked_repos().models # we assume you have already liked gpt2
        True
        >>> unlike("gpt2")
        >>> "gpt2" in list_liked_repos().models
        False
        ```
        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        response = get_session().delete(
            url=f"{self.endpoint}/api/{repo_type}s/{repo_id}/like", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def list_liked_repos(
        self,
        user: str | None = None,
        *,
        token: bool | str | None = None,
    ) -> UserLikes:
        """
        List all public repos liked by a user on huggingface.co.

        This list is public so token is optional. If `user` is not passed, it defaults to
        the logged in user.

        See also [`unlike`].

        Args:
            user (`str`, *optional*):
                Name of the user for which you want to fetch the likes.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`UserLikes`]: object containing the user name and 3 lists of repo ids (1 for
            models, 1 for datasets and 1 for Spaces).

        Raises:
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If `user` is not passed and no token found (either from argument or from machine).

        Example:
        ```python
        >>> from huggingface_hub import list_liked_repos

        >>> likes = list_liked_repos("julien-c")

        >>> likes.user
        "julien-c"

        >>> likes.models
        ["osanseviero/streamlit_1.15", "Xhaheen/ChatGPT_HF", ...]
        ```
        """
        # User is either provided explicitly or retrieved from current token.
        if user is None:
            me = self.whoami(token=token)
            if me["type"] == "user":
                user = me["name"]
            else:
                raise ValueError(
                    "Cannot list liked repos. You must provide a 'user' as input or be logged in as a user."
                )

        path = f"{self.endpoint}/api/users/{user}/likes"
        headers = self._build_hf_headers(token=token)

        likes = list(paginate(path, params={}, headers=headers))
        # Looping over a list of items similar to:
        #   {
        #       'createdAt': '2021-09-09T21:53:27.000Z',
        #       'repo': {
        #           'name': 'PaddlePaddle/PaddleOCR',
        #           'type': 'space'
        #        }
        #   }
        # Let's loop 3 times over the received list. Less efficient but more straightforward to read.
        return UserLikes(
            user=user,
            total=len(likes),
            kernels=[like["repo"]["name"] for like in likes if like["repo"]["type"] == "kernel"],
            models=[like["repo"]["name"] for like in likes if like["repo"]["type"] == "model"],
            datasets=[like["repo"]["name"] for like in likes if like["repo"]["type"] == "dataset"],
            spaces=[like["repo"]["name"] for like in likes if like["repo"]["type"] == "space"],
        )

    def list_user_repos(
        self,
        namespace: str | None = None,
        *,
        token: bool | str | None = None,
    ) -> Iterable[RepoStorageInfo]:
        """List all repositories (models, datasets, spaces, buckets) for a user or organization with storage info.

        Uses the `/api/settings/repositories` endpoint for the authenticated user or
        `/api/organizations/{namespace}/settings/repositories` for an organization.

        Args:
            namespace (`str`, *optional*):
                Organization name. If not provided, lists repos for the authenticated user.
            token (`bool` or `str`, *optional*):
                A valid user access token. Defaults to the locally saved token.

        Returns:
            `Iterable[RepoStorageInfo]`: An iterable of [`RepoStorageInfo`] objects.

        Example:
        ```python
        >>> from huggingface_hub import list_user_repos

        >>> repos = list(list_user_repos())
        >>> repos[0]
        RepoStorageInfo(id='username/my-model', type='model', ...)

        >>> # List repos from an organization
        >>> repos = list(list_user_repos(namespace="my-org"))
        ```
        """
        if namespace is not None:
            path = f"{self.endpoint}/api/organizations/{namespace}/settings/repositories"
        else:
            path = f"{self.endpoint}/api/settings/repositories"
        headers = self._build_hf_headers(token=token)
        for item in paginate(path, params={}, headers=headers):
            yield RepoStorageInfo(**item)

    @validate_hf_hub_args
    def list_repo_likers(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> Iterable[User]:
        """
        List all users who liked a given repo on the hugging Face Hub.

        See also [`list_liked_repos`].

        Args:
            repo_id (`str`):
                The repository to retrieve . Example: `"user/my-cool-model"`.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.

        Returns:
            `Iterable[User]`: an iterable of [`huggingface_hub.hf_api.User`] objects.
        """

        # Construct the API endpoint
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        path = f"{self.endpoint}/api/{repo_type}s/{repo_id}/likers"
        for liker in paginate(path, params={"limit": 1000}, headers=self._build_hf_headers(token=token)):
            yield User(
                username=liker["user"],
                fullname=liker["fullname"],
                avatar_url=liker["avatarUrl"],
                is_pro=liker.get("isPro"),
            )

    @validate_hf_hub_args
    def model_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        timeout: float | None = None,
        securityStatus: bool | None = None,
        files_metadata: bool = False,
        expand: list[ExpandModelProperty_T] | None = None,
        token: bool | str | None = None,
    ) -> ModelInfo:
        """
        Get info on one specific model on huggingface.co

        Model can be private if you pass an acceptable token or are logged in.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            revision (`str`, *optional*):
                The revision of the model repository from which to get the
                information.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.
            securityStatus (`bool`, *optional*):
                Whether to retrieve the security status from the model
                repository as well. The security status will be returned in the `security_repo_status` field.
            files_metadata (`bool`, *optional*):
                Whether or not to retrieve metadata for files in the repository
                (size, LFS metadata, etc). Defaults to `False`.
            expand (`list[ExpandModelProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `securityStatus` or `files_metadata` are passed.
                Possible values are `"author"`, `"baseModels"`, `"cardData"`, `"childrenModelCount"`, `"config"`, `"createdAt"`, `"disabled"`, `"downloads"`, `"downloadsAllTime"`, `"evalResults"`, `"gated"`, `"gguf"`, `"inference"`, `"inferenceProviderMapping"`, `"lastModified"`, `"library_name"`, `"likes"`, `"mask_token"`, `"model-index"`, `"pipeline_tag"`, `"private"`, `"safetensors"`, `"sha"`, `"siblings"`, `"spaces"`, `"tags"`, `"transformersInfo"`, `"trendingScore"`, `"widgetData"`, `"usedStorage"`, `"hashAlgorithm"`, `"storageVersion"`, and `"resourceGroup"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`huggingface_hub.hf_api.ModelInfo`]: The model repository information.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.
        """
        if expand and (securityStatus or files_metadata):
            raise ValueError("`expand` cannot be used if `securityStatus` or `files_metadata` are set.")

        headers = self._build_hf_headers(token=token)
        path = (
            f"{self.endpoint}/api/models/{repo_id}"
            if revision is None
            else (f"{self.endpoint}/api/models/{repo_id}/revision/{quote(revision, safe='')}")
        )
        params: dict = {}
        if securityStatus:
            params["securityStatus"] = True
        if files_metadata:
            params["blobs"] = True
        if expand:
            params["expand"] = expand
        r = get_session().get(path, headers=headers, timeout=timeout, params=params)
        hf_raise_for_status(r)
        data = r.json()
        return ModelInfo(**data)

    @validate_hf_hub_args
    def dataset_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        timeout: float | None = None,
        files_metadata: bool = False,
        expand: list[ExpandDatasetProperty_T] | None = None,
        token: bool | str | None = None,
    ) -> DatasetInfo:
        """
        Get info on one specific dataset on huggingface.co.

        Dataset can be private if you pass an acceptable token.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            revision (`str`, *optional*):
                The revision of the dataset repository from which to get the
                information.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.
            files_metadata (`bool`, *optional*):
                Whether or not to retrieve metadata for files in the repository
                (size, LFS metadata, etc). Defaults to `False`.
            expand (`list[ExpandDatasetProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `files_metadata` is passed.
                Possible values are `"author"`, `"cardData"`, `"citation"`, `"createdAt"`, `"disabled"`, `"description"`, `"downloads"`, `"downloadsAllTime"`, `"gated"`, `"lastModified"`, `"likes"`, `"mainSize"`, `"paperswithcode_id"`, `"private"`, `"siblings"`, `"sha"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"hashAlgorithm"`, `"storageVersion"`, and `"resourceGroup"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`hf_api.DatasetInfo`]: The dataset repository information.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.
        """
        if expand and files_metadata:
            raise ValueError("`expand` cannot be used if `files_metadata` is set.")

        headers = self._build_hf_headers(token=token)
        path = (
            f"{self.endpoint}/api/datasets/{repo_id}"
            if revision is None
            else (f"{self.endpoint}/api/datasets/{repo_id}/revision/{quote(revision, safe='')}")
        )
        params: dict = {}
        if files_metadata:
            params["blobs"] = True
        if expand:
            params["expand"] = expand

        r = get_session().get(path, headers=headers, timeout=timeout, params=params)
        hf_raise_for_status(r)
        data = r.json()
        return DatasetInfo(**data)

    @validate_hf_hub_args
    def get_dataset_leaderboard(
        self,
        repo_id: str,
        *,
        base_model_only: bool | None = None,
        token: bool | str | None = None,
        timeout: float | None = None,
    ) -> list[DatasetLeaderboardEntry]:
        """Get the leaderboard for a dataset on the Hub.

        The leaderboard ranks models based on their evaluation scores on the given benchmark
        dataset. Not all datasets have leaderboards — only benchmark datasets with evaluation
        results submitted to them. This gives a dataset-centric view of scores; for a model-centric
        view, use [`model_info`] with `expand=["evalResults"]`.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`. For example: `"allenai/olmOCR-bench"`.
            base_model_only (`bool` or `None`, *optional*):
                By default, the leaderboard only includes models that have no declared `base_model` relation
                (i.e. canonical/root repos), matching the Hub's default leaderboard view. Fine-tuned or derivative
                repos that declare a parent model are excluded. Pass `base_model_only=False` to disable this filter and
                include every submitted result, regardless of whether the model declares a base model relation.
            token (`bool` or `str`, *optional*):
                A valid user access token. Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.

        Returns:
            `list[DatasetLeaderboardEntry]`: A list of [`DatasetLeaderboardEntry`] objects representing
            the leaderboard entries, sorted by rank.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.HfHubHTTPError`]
        >       If the dataset does not have a leaderboard.

        Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> leaderboard = api.get_dataset_leaderboard("allenai/olmOCR-bench")
            >>> leaderboard[0].model_id
            'datalab-to/chandra-ocr-2'
            >>> leaderboard[0].rank
            1

            # Include fine-tuned / derivative models too
            >>> full_leaderboard = api.get_dataset_leaderboard("allenai/olmOCR-bench", base_model_only=False)
            ```
        """
        headers = self._build_hf_headers(token=token)
        path = f"{self.endpoint}/api/datasets/{repo_id}/leaderboard"
        params = {}
        if base_model_only is not None:
            params["base_model"] = base_model_only
        r = get_session().get(path, headers=headers, params=params, timeout=timeout)
        hf_raise_for_status(r)
        data = r.json()
        return [DatasetLeaderboardEntry(**entry) for entry in data]

    @validate_hf_hub_args
    def space_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        timeout: float | None = None,
        files_metadata: bool = False,
        expand: list[ExpandSpaceProperty_T] | None = None,
        token: bool | str | None = None,
    ) -> SpaceInfo:
        """
        Get info on one specific Space on huggingface.co.

        Space can be private if you pass an acceptable token.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            revision (`str`, *optional*):
                The revision of the space repository from which to get the
                information.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.
            files_metadata (`bool`, *optional*):
                Whether or not to retrieve metadata for files in the repository
                (size, LFS metadata, etc). Defaults to `False`.
            expand (`list[ExpandSpaceProperty_T]`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `full` is passed.
                Possible values are `"author"`, `"cardData"`, `"createdAt"`, `"datasets"`, `"disabled"`, `"lastModified"`, `"likes"`, `"models"`, `"private"`, `"region"`, `"runtime"`, `"sdk"`, `"siblings"`, `"sha"`, `"subdomain"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"visibility"`, `"hashAlgorithm"`, `"storageVersion"`, and `"resourceGroup"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`~hf_api.SpaceInfo`]: The space repository information.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.
        """
        if expand and files_metadata:
            raise ValueError("`expand` cannot be used if `files_metadata` is set.")

        headers = self._build_hf_headers(token=token)
        path = (
            f"{self.endpoint}/api/spaces/{repo_id}"
            if revision is None
            else (f"{self.endpoint}/api/spaces/{repo_id}/revision/{quote(revision, safe='')}")
        )
        params: dict = {}
        if files_metadata:
            params["blobs"] = True
        if expand:
            params["expand"] = expand

        r = get_session().get(path, headers=headers, timeout=timeout, params=params)
        hf_raise_for_status(r)
        data = r.json()
        return SpaceInfo(**data)

    @validate_hf_hub_args
    def kernel_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        timeout: float | None = None,
        token: bool | str | None = None,
    ) -> KernelInfo:
        """
        Get info on one specific kernel on huggingface.co.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            revision (`str`, *optional*):
                The revision of the kernel repository from which to get the
                information.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`~hf_api.ModelInfo`]: The kernel repository information.
        """
        headers = self._build_hf_headers(token=token)
        path = (
            f"{self.endpoint}/api/kernels/{repo_id}"
            if revision is None
            else (f"{self.endpoint}/api/kernels/{repo_id}/revision/{quote(revision, safe='')}")
        )
        r = get_session().get(path, headers=headers, timeout=timeout)
        hf_raise_for_status(r)
        data = r.json()
        return KernelInfo(**data)

    @validate_hf_hub_args
    def repo_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        repo_type: str | None = None,
        timeout: float | None = None,
        files_metadata: bool = False,
        expand: list[ExpandModelProperty_T]
        | list[ExpandDatasetProperty_T]
        | list[ExpandSpaceProperty_T]
        | None = None,
        token: bool | str | None = None,
    ) -> ModelInfo | DatasetInfo | SpaceInfo | KernelInfo:
        """
        Get the info object for a given repo of a given type.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            revision (`str`, *optional*):
                The revision of the repository from which to get the
                information.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space,
                `None` or `"model"` if getting repository info from a model. Default is `None`.
            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.
            expand (`ExpandModelProperty_T` or `ExpandDatasetProperty_T` or `ExpandSpaceProperty_T`, *optional*):
                List properties to return in the response. When used, only the properties in the list will be returned.
                This parameter cannot be used if `files_metadata` is passed.
                For an exhaustive list of available properties, check out [`model_info`], [`dataset_info`] or [`space_info`].
            files_metadata (`bool`, *optional*):
                Whether or not to retrieve metadata for files in the repository
                (size, LFS metadata, etc). Defaults to `False`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Union[SpaceInfo, DatasetInfo, ModelInfo]`: The repository information, as a
            [`huggingface_hub.hf_api.DatasetInfo`], [`huggingface_hub.hf_api.ModelInfo`]
            or [`huggingface_hub.hf_api.SpaceInfo`] object.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.
        """
        match repo_type:
            case None | "model":
                method = self.model_info
            case "dataset":
                method = self.dataset_info  # type: ignore
            case "space":
                method = self.space_info  # type: ignore
            case "kernel":
                # No expand/files_metadata for kernels
                return self.kernel_info(repo_id, revision=revision, token=token, timeout=timeout)
            case _:
                raise ValueError("Unsupported repo type.")
        return method(
            repo_id,
            revision=revision,
            token=token,
            timeout=timeout,
            expand=expand,  # type: ignore
            files_metadata=files_metadata,
        )

    @validate_hf_hub_args
    @flag_as_download_call
    def resolve_revision(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        token: bool | str | None = None,
    ) -> ResolvedRevision:
        """Resolve a revision (branch, tag, PR ref) to a commit hash.

        This is meant for libraries that download and load several components of a repo separately (config,
        weights, tokenizer, ...). Resolving the revision once and passing the returned [`ResolvedRevision`] around
        guarantees that every subsequent call targets the exact same commit, even if the repo is updated in the
        meantime. It also saves HTTP calls, as downloads made with a commit hash can be served from the local
        cache without contacting the Hub.

        The `revision` -> `commit hash` mapping is cached on disk (in the `refs/` folder of the cache), on a
        best-effort basis. If the Hub cannot be reached later on (offline mode, connection error, timeout, Hub
        downtime, ...), the cached value is used as a fallback.

        > [!TIP]
        > If you only need to download a full repo snapshot, a single [`snapshot_download`] call is enough and
        > already does the right thing. `resolve_revision` is only useful when downloading files separately.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"`, `"space"` or `"kernel"` if the repo is a dataset, space or kernel repo,
                `None` or `"model"` if it is a model. Default is `None`.
            revision (`str`, *optional*):
                The revision to resolve. Can be a branch name, a tag, a PR ref or a commit hash. Defaults to the
                default branch. If a [`ResolvedRevision`] is passed, it is returned as is - unless it was resolved
                against another repo, in which case the revision it initially requested is resolved again.
            cache_dir (`str`, `Path`, *optional*):
                Path to the folder where cached files are stored. Defaults to the value of `HF_HUB_CACHE`.
            local_files_only (`bool`, *optional*, defaults to `False`):
                If `True`, resolve the revision from the local cache only, without contacting the Hub.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`ResolvedRevision`]: A `str` subclass holding both the requested revision and the commit hash it resolves to.

        Raises:
            [`~errors.RevisionResolutionError`]
                If the revision cannot be resolved: the Hub could not be reached and nothing is cached locally.
            [`~errors.RevisionNotFoundError`]
                If the revision does not exist on the Hub.
            [`~errors.RepositoryNotFoundError`]
                If the repository cannot be found. This may be because it doesn't exist, or because it is set to
                `private` and you do not have access.

        Example:
            ```py
            >>> from huggingface_hub import hf_hub_download, resolve_revision
            >>> revision = resolve_revision("openai-community/gpt2")
            >>> revision
            ResolvedRevision(initial=None, resolved='607a30d783dfa663caf39e06633721c8d4cfcd7e')

            # Pass it around: every download is pinned to the same commit
            >>> config = hf_hub_download("openai-community/gpt2", "config.json", revision=revision)
            >>> weights = hf_hub_download("openai-community/gpt2", "model.safetensors", revision=revision)
            ```
        """

        from .file_download import (
            REGEX_COMMIT_HASH,
            _cache_commit_hash_for_specific_revision,
            _detach_tracebacks,
            _validate_commit_hash,
            repo_folder_name,
        )

        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        if isinstance(revision, ResolvedRevision):
            # A commit hash means nothing outside of the repo it was resolved for. `_repo_id=None` means the repo is
            # unknown (instance built by hand), in which case it is assumed to fit any repo.
            if revision._repo_id is None or (revision._repo_id, revision._repo_type) == (repo_id, repo_type):
                return revision  # already resolved for this repo => nothing to do
            revision = revision.initial  # resolved for another repo => resolve what was initially requested
        if revision is not None and REGEX_COMMIT_HASH.fullmatch(revision):
            return ResolvedRevision(resolved=revision, initial=revision, repo_id=repo_id, repo_type=repo_type)

        if cache_dir is None:
            cache_dir = constants.HF_HUB_CACHE
        storage_folder = str(
            Path(cache_dir).expanduser().resolve() / repo_folder_name(repo_id=repo_id, repo_type=repo_type)
        )

        error: Exception | None = None
        if not local_files_only:
            try:
                sha = self.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision, token=token).sha
                assert sha is not None, "Repo info returned from server must have a revision sha."
                _validate_commit_hash(sha)
                try:  # best-effort caching, e.g. cache folder might be read-only
                    _cache_commit_hash_for_specific_revision(
                        storage_folder, revision or constants.DEFAULT_REVISION, sha
                    )
                except OSError as e:
                    logger.warning(f"Ignored error while caching commit hash for '{repo_id}': {e}.")
                return ResolvedRevision(resolved=sha, initial=revision, repo_id=repo_id, repo_type=repo_type)
            except httpx2.ProxyError:
                # Actually raise on proxy error: a misconfigured proxy is not an unreachable Hub
                raise
            except (httpx2.TransportError, OfflineModeIsEnabled) as e:
                # Hub cannot be reached (offline mode, connection error, timeout, ...) => fallback on cache
                error = e
            except HfHubHTTPError as e:
                if e.response.status_code < 500:
                    raise  # the Hub answered: repo/revision not found, missing permissions, ... => raise as is
                error = e  # Hub is down => fallback on cache
            # `error` outlives its `except` block => break the error -> traceback -> frame -> error cycle
            if error is not None:
                _detach_tracebacks(error)

        ref_path = Path(storage_folder) / "refs" / (revision or constants.DEFAULT_REVISION)
        if ref_path.is_file():
            if error is not None:
                logger.warning(f"Could not reach the Hub ({error}). Using cached commit hash for '{repo_id}'.")
            return ResolvedRevision(
                resolved=ref_path.read_text().strip(), initial=revision, repo_id=repo_id, repo_type=repo_type
            )

        reason = (
            "'local_files_only=True' is set"
            if error is None
            else f"the Hub could not be reached ({error.__class__.__name__}: {error})"
        )
        raise RevisionResolutionError(
            f"Cannot resolve revision '{revision or constants.DEFAULT_REVISION}' for {repo_type} '{repo_id}':"
            f" {reason} and no matching entry was found in the local cache ('{ref_path}')."
        ) from error

    @validate_hf_hub_args
    def repo_exists(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> bool:
        """
        Checks if a repository exists on the Hugging Face Hub.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space,
                `None` or `"model"` if getting repository info from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            True if the repository exists, False otherwise.

        Examples:
            ```py
            >>> from huggingface_hub import repo_exists
            >>> repo_exists("google/gemma-7b")
            True
            >>> repo_exists("google/not-a-repo")
            False
            ```
        """
        try:
            self.repo_info(repo_id=repo_id, repo_type=repo_type, token=token)
            return True
        except GatedRepoError:
            return True  # we don't have access but it exists
        except RepositoryNotFoundError:
            return False

    @validate_hf_hub_args
    def revision_exists(
        self,
        repo_id: str,
        revision: str,
        *,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> bool:
        """
        Checks if a specific revision exists on a repo on the Hugging Face Hub.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            revision (`str`):
                The revision of the repository to check.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space,
                `None` or `"model"` if getting repository info from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            True if the repository and the revision exists, False otherwise.

        Examples:
            ```py
            >>> from huggingface_hub import revision_exists
            >>> revision_exists("google/gemma-7b", "float16")
            True
            >>> revision_exists("google/gemma-7b", "not-a-revision")
            False
            ```
        """
        try:
            self.repo_info(repo_id=repo_id, revision=revision, repo_type=repo_type, token=token)
            return True
        except RevisionNotFoundError:
            return False
        except RepositoryNotFoundError:
            return False

    @validate_hf_hub_args
    def file_exists(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
    ) -> bool:
        """
        Checks if a file exists in a repository on the Hugging Face Hub.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            filename (`str`):
                The name of the file to check, for example:
                `"config.json"`
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space,
                `None` or `"model"` if getting repository info from a model. Default is `None`.
            revision (`str`, *optional*):
                The revision of the repository from which to get the information. Defaults to `"main"` branch.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            True if the file exists, False otherwise.

        Examples:
            ```py
            >>> from huggingface_hub import file_exists
            >>> file_exists("bigcode/starcoder", "config.json")
            True
            >>> file_exists("bigcode/starcoder", "not-a-file")
            False
            >>> file_exists("bigcode/not-a-repo", "config.json")
            False
            ```
        """

        from .file_download import get_hf_file_metadata, hf_hub_url

        url = hf_hub_url(
            repo_id=repo_id, repo_type=repo_type, revision=revision, filename=filename, endpoint=self.endpoint
        )
        try:
            if token is None:
                token = self.token
            get_hf_file_metadata(url, token=token)
            return True
        except GatedRepoError:  # raise specifically on gated repo
            raise
        except (RepositoryNotFoundError, RemoteEntryNotFoundError, RevisionNotFoundError):
            return False

    @validate_hf_hub_args
    def list_repo_files(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> list[str]:
        """
        Get the list of files in a given repo.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            revision (`str`, *optional*):
                The revision of the repository from which to get the information.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to
                a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[str]`: the list of files in a given repository.
        """
        return [
            f.rfilename
            for f in self.list_repo_tree(
                repo_id=repo_id, recursive=True, revision=revision, repo_type=repo_type, token=token
            )
            if isinstance(f, RepoFile)
        ]

    @validate_hf_hub_args
    def list_repo_tree(
        self,
        repo_id: str,
        path_in_repo: str | None = None,
        *,
        recursive: bool = False,
        expand: bool = False,
        revision: str | None = None,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> Iterable[RepoFile | RepoFolder]:
        """
        List a repo tree's files and folders and get information about them.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            path_in_repo (`str`, *optional*):
                Relative path of the tree (folder) in the repo, for example:
                `"checkpoints/1fec34a/results"`. Will default to the root tree (folder) of the repository.
            recursive (`bool`, *optional*, defaults to `False`):
                Whether to list tree's files and folders recursively.
            expand (`bool`, *optional*, defaults to `False`):
                Whether to fetch more information about the tree's files and folders (e.g. last commit and files' security scan results). This
                operation is more expensive for the server so only 50 results are returned per page (instead of 1000).
                As pagination is implemented in `huggingface_hub`, this is transparent for you except for the time it
                takes to get the results.
            revision (`str`, *optional*):
                The revision of the repository from which to get the tree. Defaults to `"main"` branch.
            repo_type (`str`, *optional*):
                The type of the repository from which to get the tree (`"model"`, `"dataset"`, `"space"` or `"kernel"`).
                Defaults to `"model"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[Union[RepoFile, RepoFolder]]`:
                The information about the tree's files and folders, as an iterable of [`RepoFile`] and [`RepoFolder`] objects. The order of the files and folders is
                not guaranteed.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
                does not exist.
            [`~utils.RevisionNotFoundError`]:
                If revision is not found (error 404) on the repo.
            [`~utils.RemoteEntryNotFoundError`]:
                If the tree (folder) does not exist (error 404) on the repo.

        Examples:

            Get information about a repo's tree.
            ```py
            >>> from huggingface_hub import list_repo_tree
            >>> repo_tree = list_repo_tree("lysandre/arxiv-nlp")
            >>> repo_tree
            <generator object HfApi.list_repo_tree at 0x7fa4088e1ac0>
            >>> list(repo_tree)
            [
                RepoFile(path='.gitattributes', size=391, blob_id='ae8c63daedbd4206d7d40126955d4e6ab1c80f8f', lfs=None, last_commit=None, security=None),
                RepoFile(path='README.md', size=391, blob_id='43bd404b159de6fba7c2f4d3264347668d43af25', lfs=None, last_commit=None, security=None),
                RepoFile(path='config.json', size=554, blob_id='2f9618c3a19b9a61add74f70bfb121335aeef666', lfs=None, last_commit=None, security=None),
                RepoFile(
                    path='flax_model.msgpack', size=497764107, blob_id='8095a62ccb4d806da7666fcda07467e2d150218e',
                    lfs={'size': 497764107, 'sha256': 'd88b0d6a6ff9c3f8151f9d3228f57092aaea997f09af009eefd7373a77b5abb9', 'pointer_size': 134}, last_commit=None, security=None
                ),
                RepoFile(path='merges.txt', size=456318, blob_id='226b0752cac7789c48f0cb3ec53eda48b7be36cc', lfs=None, last_commit=None, security=None),
                RepoFile(
                    path='pytorch_model.bin', size=548123560, blob_id='64eaa9c526867e404b68f2c5d66fd78e27026523',
                    lfs={'size': 548123560, 'sha256': '9be78edb5b928eba33aa88f431551348f7466ba9f5ef3daf1d552398722a5436', 'pointer_size': 134}, last_commit=None, security=None
                ),
                RepoFile(path='vocab.json', size=898669, blob_id='b00361fece0387ca34b4b8b8539ed830d644dbeb', lfs=None, last_commit=None, security=None)]
            ]
            ```

            Get even more information about a repo's tree (last commit and files' security scan results)
            ```py
            >>> from huggingface_hub import list_repo_tree
            >>> repo_tree = list_repo_tree("prompthero/openjourney-v4", expand=True)
            >>> list(repo_tree)
            [
                RepoFolder(
                    path='feature_extractor',
                    tree_id='aa536c4ea18073388b5b0bc791057a7296a00398',
                    last_commit={
                        'oid': '47b62b20b20e06b9de610e840282b7e6c3d51190',
                        'title': 'Upload diffusers weights (#48)',
                        'date': datetime.datetime(2023, 3, 21, 9, 5, 27, tzinfo=datetime.timezone.utc)
                    }
                ),
                RepoFolder(
                    path='safety_checker',
                    tree_id='65aef9d787e5557373fdf714d6c34d4fcdd70440',
                    last_commit={
                        'oid': '47b62b20b20e06b9de610e840282b7e6c3d51190',
                        'title': 'Upload diffusers weights (#48)',
                        'date': datetime.datetime(2023, 3, 21, 9, 5, 27, tzinfo=datetime.timezone.utc)
                    }
                ),
                RepoFile(
                    path='model_index.json',
                    size=582,
                    blob_id='d3d7c1e8c3e78eeb1640b8e2041ee256e24c9ee1',
                    lfs=None,
                    last_commit={
                        'oid': 'b195ed2d503f3eb29637050a886d77bd81d35f0e',
                        'title': 'Fix deprecation warning by changing `CLIPFeatureExtractor` to `CLIPImageProcessor`. (#54)',
                        'date': datetime.datetime(2023, 5, 15, 21, 41, 59, tzinfo=datetime.timezone.utc)
                    },
                    security={
                        'safe': True,
                        'av_scan': {'virusFound': False, 'virusNames': None},
                        'pickle_import_scan': None
                    }
                )
                ...
            ]
            ```
        """
        for page, _ in self._iter_repo_tree_pages(
            repo_id,
            path_in_repo,
            recursive=recursive,
            expand=expand,
            revision=revision,
            repo_type=repo_type,
            token=token,
        ):
            yield from page

    def _iter_repo_tree_pages(
        self,
        repo_id: str,
        path_in_repo: str | None = None,
        *,
        recursive: bool = False,
        expand: bool = False,
        revision: str | None = None,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> Iterable[tuple[list[RepoFile | RepoFolder], bool]]:
        """Same as [`HfApi.list_repo_tree`] but yields the results page by page and with a `finished` boolean.

        Internal method: pagination is capped by the Hub (1000 entries per page, 50 when `expand=True`)
        and is cursor-based, so listing a large tree requires to follow the pages one by one. Yielding
        page per page allows a caller to stop in the middle of the pagination and re-dispatch the
        remaining of a sub-tree to (cheaper to list) sub-directories. See [`HfFileSystem`].
        """
        repo_type = repo_type or constants.REPO_TYPE_MODEL
        revision = quote(revision, safe="") if revision is not None else constants.DEFAULT_REVISION
        headers = self._build_hf_headers(token=token)

        encoded_path_in_repo = "/" + quote(path_in_repo, safe="") if path_in_repo else ""
        tree_url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/tree/{revision}{encoded_path_in_repo}"
        for page, finished in _paginate_pages(
            path=tree_url, headers=headers, params={"recursive": recursive, "expand": expand}
        ):
            yield (
                [
                    RepoFile(**path_info) if path_info["type"] == "file" else RepoFolder(**path_info)
                    for path_info in page
                ],
                finished,
            )

    @validate_hf_hub_args
    def verify_repo_checksums(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        local_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
    ) -> FolderVerification:
        """
        Verify local files for a repo against Hub checksums.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            repo_type (`str`, *optional*):
                The type of the repository from which to get the tree (`"model"`, `"dataset"` or `"space"`.
                Defaults to `"model"`.
            revision (`str`, *optional*):
                The revision of the repository from which to get the tree. Defaults to `"main"` branch.
            local_dir (`str` or `Path`, *optional*):
                The local directory to verify.
            cache_dir (`str` or `Path`, *optional*):
                The cache directory to verify.
            token (Union[bool, str, None], optional):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`FolderVerification`]: a structured result containing the verification details.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
                does not exist.
            [`~utils.RevisionNotFoundError`]:
                If revision is not found (error 404) on the repo.

        """

        from .utils._verification import collect_local_files, resolve_local_root, verify_maps

        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        if local_dir is not None and cache_dir is not None:
            raise ValueError("Pass either `local_dir` or `cache_dir`, not both.")

        root, remote_revision = resolve_local_root(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            local_dir=Path(local_dir) if local_dir is not None else None,
        )
        local_by_path = collect_local_files(root)

        # get remote entries (only files, not folders)
        remote_by_path: dict[str, RepoFile] = {}
        for entry in self.list_repo_tree(
            repo_id=repo_id, recursive=True, revision=remote_revision, repo_type=repo_type, token=token
        ):
            if isinstance(entry, RepoFile):
                remote_by_path[entry.path] = entry

        return verify_maps(
            remote_by_path=remote_by_path,
            local_by_path=local_by_path,
            revision=remote_revision,
            verified_path=root,
        )

    @validate_hf_hub_args
    def list_repo_refs(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        include_pull_requests: bool = False,
        token: str | bool | None = None,
    ) -> GitRefs:
        """
        Get the list of refs of a given repo (both tags and branches).

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"`, `"space"` or `"kernel"` if listing refs from a dataset, a Space or a Kernel,
                `None` or `"model"` if listing from a model. Default is `None`.
            include_pull_requests (`bool`, *optional*):
                Whether to include refs from pull requests in the list. Defaults to `False`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:
        ```py
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> api.list_repo_refs("gpt2")
        GitRefs(branches=[GitRefInfo(name='main', ref='refs/heads/main', target_commit='e7da7f221d5bf496a48136c0cd264e630fe9fcc8')], converts=[], tags=[])

        >>> api.list_repo_refs("bigcode/the-stack", repo_type='dataset')
        GitRefs(
            branches=[
                GitRefInfo(name='main', ref='refs/heads/main', target_commit='18edc1591d9ce72aa82f56c4431b3c969b210ae3'),
                GitRefInfo(name='v1.1.a1', ref='refs/heads/v1.1.a1', target_commit='f9826b862d1567f3822d3d25649b0d6d22ace714')
            ],
            converts=[],
            tags=[
                GitRefInfo(name='v1.0', ref='refs/tags/v1.0', target_commit='c37a8cd1e382064d8aced5e05543c5f7753834da')
            ]
        )
        ```

        Returns:
            [`GitRefs`]: object containing all information about branches and tags for a
            repo on the Hub.
        """
        repo_type = repo_type or constants.REPO_TYPE_MODEL
        response = get_session().get(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/refs",
            headers=self._build_hf_headers(token=token),
            params={"include_prs": 1} if include_pull_requests else {},
        )
        hf_raise_for_status(response)
        data = response.json()

        def _format_as_git_ref_info(item: dict) -> GitRefInfo:
            return GitRefInfo(name=item["name"], ref=item["ref"], target_commit=item["targetCommit"])

        return GitRefs(
            branches=[_format_as_git_ref_info(item) for item in data["branches"]],
            converts=[_format_as_git_ref_info(item) for item in data["converts"]],
            tags=[_format_as_git_ref_info(item) for item in data["tags"]],
            pull_requests=[_format_as_git_ref_info(item) for item in data["pullRequests"]]
            if include_pull_requests
            else None,
        )

    @validate_hf_hub_args
    def list_repo_commits(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        token: bool | str | None = None,
        revision: str | None = None,
        formatted: bool = False,
    ) -> list[GitCommitInfo]:
        """
        Get the list of commits of a given revision for a repo on the Hub.

        Commits are sorted by date (last commit first).

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if listing commits from a dataset or a Space, `None` or `"model"` if
                listing from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            formatted (`bool`):
                Whether to return the HTML-formatted title and description of the commits. Defaults to False.

        Example:
        ```py
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()

        # Commits are sorted by date (last commit first)
        >>> initial_commit = api.list_repo_commits("gpt2")[-1]

        # Initial commit is always a system commit containing the `.gitattributes` file.
        >>> initial_commit
        GitCommitInfo(
            commit_id='9b865efde13a30c13e0a33e536cf3e4a5a9d71d8',
            authors=['system'],
            created_at=datetime.datetime(2019, 2, 18, 10, 36, 15, tzinfo=datetime.timezone.utc),
            title='initial commit',
            message='',
            formatted_title=None,
            formatted_message=None
        )

        # Create an empty branch by deriving from initial commit
        >>> api.create_branch("gpt2", branch="new_empty_branch", revision=initial_commit.commit_id)
        ```

        Returns:
            list[[`GitCommitInfo`]]: list of objects containing information about the commits for a repo on the Hub.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
                does not exist.
            [`~utils.RevisionNotFoundError`]:
                If revision is not found (error 404) on the repo.
        """
        repo_type = repo_type or constants.REPO_TYPE_MODEL
        revision = quote(revision, safe="") if revision is not None else constants.DEFAULT_REVISION

        # Paginate over results and return the list of commits.
        return [
            GitCommitInfo(
                commit_id=item["id"],
                authors=[author["user"] for author in item["authors"]],
                created_at=parse_datetime(item["date"]),
                title=item["title"],
                message=item["message"],
                formatted_title=item.get("formatted", {}).get("title"),
                formatted_message=item.get("formatted", {}).get("message"),
            )
            for item in paginate(
                f"{self.endpoint}/api/{repo_type}s/{repo_id}/commits/{revision}",
                headers=self._build_hf_headers(token=token),
                params={"expand[]": "formatted"} if formatted else {},
            )
        ]

    @validate_hf_hub_args
    def get_paths_info(
        self,
        repo_id: str,
        paths: list[str] | str,
        *,
        expand: bool = False,
        revision: str | None = None,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> list[RepoFile | RepoFolder]:
        """
        Get information about a repo's paths.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            paths (`Union[list[str], str]`, *optional*):
                The paths to get information about. If a path do not exist, it is ignored without raising
                an exception.
            expand (`bool`, *optional*, defaults to `False`):
                Whether to fetch more information about the paths (e.g. last commit and files' security scan results). This
                operation is more expensive for the server so only 50 results are returned per page (instead of 1000).
                As pagination is implemented in `huggingface_hub`, this is transparent for you except for the time it
                takes to get the results.
            revision (`str`, *optional*):
                The revision of the repository from which to get the information. Defaults to `"main"` branch.
            repo_type (`str`, *optional*):
                The type of the repository from which to get the information (`"model"`, `"dataset"` or `"space"`.
                Defaults to `"model"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[Union[RepoFile, RepoFolder]]`:
                The information about the paths, as a list of [`RepoFile`] and [`RepoFolder`] objects.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
                does not exist.
            [`~utils.RevisionNotFoundError`]:
                If revision is not found (error 404) on the repo.

        Example:
        ```py
        >>> from huggingface_hub import get_paths_info
        >>> paths_info = get_paths_info("allenai/c4", ["README.md", "en"], repo_type="dataset")
        >>> paths_info
        [
            RepoFile(path='README.md', size=2379, blob_id='f84cb4c97182890fc1dbdeaf1a6a468fd27b4fff', lfs=None, last_commit=None, security=None),
            RepoFolder(path='en', tree_id='dc943c4c40f53d02b31ced1defa7e5f438d5862e', last_commit=None)
        ]
        ```
        """
        repo_type = repo_type or constants.REPO_TYPE_MODEL
        revision = quote(revision, safe="") if revision is not None else constants.DEFAULT_REVISION
        headers = self._build_hf_headers(token=token)

        response = get_session().post(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/paths-info/{revision}",
            data={
                "paths": paths if isinstance(paths, list) else [paths],
                "expand": expand,
            },
            headers=headers,
        )
        hf_raise_for_status(response)
        paths_info = response.json()
        return [
            RepoFile(**path_info) if path_info["type"] == "file" else RepoFolder(**path_info)
            for path_info in paths_info
        ]

    @validate_hf_hub_args
    def super_squash_history(
        self,
        repo_id: str,
        *,
        branch: str | None = None,
        commit_message: str | None = None,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ) -> None:
        """Squash commit history on a branch for a repo on the Hub.

        Squashing the repo history is useful when you know you'll make hundreds of commits and you don't want to
        clutter the history. Squashing commits can only be performed from the head of a branch.

        > [!WARNING]
        > Once squashed, the commit history cannot be retrieved. This is a non-revertible operation.

        > [!WARNING]
        > Once the history of a branch has been squashed, it is not possible to merge it back into another branch since
        > their history will have diverged.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a `/`.
            branch (`str`, *optional*):
                The branch to squash. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The commit message to use for the squashed commit.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if listing commits from a dataset or a Space, `None` or `"model"` if
                listing from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
                does not exist.
            [`~utils.RevisionNotFoundError`]:
                If the branch to squash cannot be found.
            [`~utils.BadRequestError`]:
                If invalid reference for a branch. You cannot squash history on tags.

        Example:
        ```py
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()

        # Create repo
        >>> repo_id = api.create_repo("test-squash").repo_id

        # Make a lot of commits.
        >>> api.upload_file(repo_id=repo_id, path_in_repo="file.txt", path_or_fileobj=b"content")
        >>> api.upload_file(repo_id=repo_id, path_in_repo="lfs.bin", path_or_fileobj=b"content")
        >>> api.upload_file(repo_id=repo_id, path_in_repo="file.txt", path_or_fileobj=b"another_content")

        # Squash history
        >>> api.super_squash_history(repo_id=repo_id)
        ```
        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        if repo_type not in constants.REPO_TYPES:
            raise ValueError("Invalid repo type")
        if branch is None:
            branch = constants.DEFAULT_REVISION

        # Prepare request
        url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/super-squash/{quote(branch, safe='')}"
        headers = self._build_hf_headers(token=token)
        commit_message = commit_message or f"Super-squash branch '{branch}' using huggingface_hub"

        # Super-squash
        response = get_session().post(url=url, headers=headers, json={"message": commit_message})
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def list_lfs_files(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> Iterable[LFSFileInfo]:
        """
        List all LFS files in a repo on the Hub.

        This is primarily useful to count how much storage a repo is using and to eventually clean up large files
        with [`permanently_delete_lfs_files`]. Note that this would be a permanent action that will affect all commits
        referencing this deleted files and that cannot be undone.

        Args:
            repo_id (`str`):
                The repository for which you are listing LFS files.
            repo_type (`str`, *optional*):
                Type of repository. Set to `"dataset"` or `"space"` if listing from a dataset or space, `None` or
                `"model"` if listing from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[LFSFileInfo]`: An iterator of [`LFSFileInfo`] objects.

        Example:
            ```py
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> lfs_files = api.list_lfs_files("username/my-cool-repo")

            # Filter files to delete based on a combination of `filename`, `pushed_at`, `ref` or `size`.
            # e.g. select only LFS files in the "checkpoints" folder
            >>> lfs_files_to_delete = (lfs_file for lfs_file in lfs_files if lfs_file.filename.startswith("checkpoints/"))

            # Permanently delete LFS files
            >>> api.permanently_delete_lfs_files("username/my-cool-repo", lfs_files_to_delete)
            ```
        """
        # Prepare request
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/lfs-files"
        headers = self._build_hf_headers(token=token)

        # Paginate over LFS items
        for item in paginate(url, params={}, headers=headers):
            yield LFSFileInfo(**item)

    @validate_hf_hub_args
    def permanently_delete_lfs_files(
        self,
        repo_id: str,
        lfs_files: Iterable[LFSFileInfo],
        *,
        rewrite_history: bool = True,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Permanently delete LFS files from a repo on the Hub.

        > [!WARNING]
        > This is a permanent action that will affect all commits referencing the deleted files and might corrupt your
        > repository. This is a non-revertible operation. Use it only if you know what you are doing.

        Args:
            repo_id (`str`):
                The repository for which you are listing LFS files.
            lfs_files (`Iterable[LFSFileInfo]`):
                An iterable of [`LFSFileInfo`] items to permanently delete from the repo. Use [`list_lfs_files`] to list
                all LFS files from a repo.
            rewrite_history (`bool`, *optional*, default to `True`):
                Whether to rewrite repository history to remove file pointers referencing the deleted LFS files (recommended).
            repo_type (`str`, *optional*):
                Type of repository. Set to `"dataset"` or `"space"` if listing from a dataset or space, `None` or
                `"model"` if listing from a model. Default is `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:
            ```py
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> lfs_files = api.list_lfs_files("username/my-cool-repo")

            # Filter files to delete based on a combination of `filename`, `pushed_at`, `ref` or `size`.
            # e.g. select only LFS files in the "checkpoints" folder
            >>> lfs_files_to_delete = (lfs_file for lfs_file in lfs_files if lfs_file.filename.startswith("checkpoints/"))

            # Permanently delete LFS files
            >>> api.permanently_delete_lfs_files("username/my-cool-repo", lfs_files_to_delete)
            ```
        """
        # Prepare request
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/lfs-files/batch"
        headers = self._build_hf_headers(token=token)

        # Delete LFS items by batches of 1000
        for batch in chunk_iterable(lfs_files, 1000):
            shas = [item.file_oid for item in batch]
            if len(shas) == 0:
                return
            payload = {
                "deletions": {
                    "sha": shas,
                    "rewriteHistory": rewrite_history,
                }
            }
            response = get_session().post(url, headers=headers, json=payload)
            hf_raise_for_status(response)

    def list_space_templates(self, *, token: str | bool | None = None) -> list[SpaceTemplate]:
        """List the official Space templates available on the Hub.

        The `repo_id` of a returned template (or its short `name`) can be passed as `space_template`
        to [`HfApi.create_repo`] to seed a new Space from that template.

        Args:
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[SpaceTemplate]`: The list of available Space templates.

        Example:
            ```py
            >>> from huggingface_hub import list_space_templates
            >>> templates = list_space_templates()
            >>> templates[0]
            SpaceTemplate(name='Streamlit', repo_id='streamlit/streamlit-template-space', sdk='docker', preferred_private=False)
            ```
        """
        r = get_session().get(f"{self.endpoint}/api/spaces/templates", headers=self._build_hf_headers(token=token))
        hf_raise_for_status(r)
        return [SpaceTemplate(item) for item in r.json()["templates"]]

    @validate_hf_hub_args
    def create_repo(
        self,
        repo_id: str,
        *,
        token: str | bool | None = None,
        private: bool | None = None,
        visibility: RepoVisibility_T | None = None,
        repo_type: str | None = None,
        exist_ok: bool = False,
        resource_group_id: str | None = None,
        region: REPO_REGIONS | None = None,
        space_sdk: str | None = None,
        space_hardware: SpaceHardware | None = None,
        space_sleep_time: int | None = None,
        space_secrets: list[dict[str, str]] | None = None,
        space_variables: list[dict[str, str]] | None = None,
        space_volumes: list[Volume] | None = None,
        space_template: str | None = None,
    ) -> RepoUrl:
        """Create an empty repo on the HuggingFace Hub.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            private (`bool`, *optional*):
                Whether to make the repo private. If `None` (default), the repo will be public unless the organization's default is private. This value is ignored if the repo already exists. Cannot be passed together with `visibility`.
            visibility (`Literal["public", "private", "protected"]`, *optional*):
                Visibility of the repo. Can be `"public"` or `"private"`, or `"protected"` for Spaces. If `None`
                (default), the repo will be public unless the organization's default is private. This value is ignored
                if the repo already exists.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            exist_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if repo already exists.
            resource_group_id (`str`, *optional*):
                Resource group in which to create the repo. Resource groups is only available for Enterprise Hub organizations and
                allow to define which members of the organization can access the resource. The ID of a resource group
                can be found in the URL of the resource's page on the Hub (e.g. `"66670e5163145ca562cb1988"`).
                To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.
            region (`Literal["us", "eu"]`, *optional*):
                Cloud region in which to create the repo. Can be one of `"us"` or `"eu"`. If not specified, the repo will be
                created in the default region. Requires Team plan or above.
            space_sdk (`str`, *optional*):
                Choice of SDK to use if repo_type is "space". Can be "streamlit", "gradio", "docker", or "static".
                `"static"` Spaces are free for everyone. Other SDKs run on compute: on the free `cpu-basic` hardware,
                they require a subscription (PRO for users, Team or Enterprise for organizations), while paid hardware
                only requires billing (a payment method and prepaid credits).
            space_hardware (`SpaceHardware` or `str`, *optional*):
                Choice of Hardware if repo_type is "space". See [`SpaceHardware`] for a complete list.
            space_sleep_time (`int`, *optional*):
                Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want
                your Space to sleep (default behavior for upgraded hardware). For free hardware, you can't configure
                the sleep time (value is fixed to 48 hours of inactivity).
                See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.
            space_secrets (`list[dict[str, str]]`, *optional*):
                A list of secret keys to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional.
                For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.
            space_variables (`list[dict[str, str]]`, *optional*):
                A list of public environment variables to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional.
                For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.
            space_volumes (`list[Volume]`, *optional*):
                A list of [`Volume`] objects to mount in the Space at creation time. Each volume has a `type`
                (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), a `source` (repo or bucket ID), a `mount_path`
                (path inside the container), and optional `revision`, `read_only`, and `path` fields.
                Only applicable if repo_type is "space".
            space_template (`str`, *optional*):
                Seed the new Space from an official template. Can be either the template repo id
                (e.g. `"SpacesExamples/jupyterlab"`) or its short name (e.g. `"JupyterLab"`). Use
                [`HfApi.list_space_templates`] to list available templates. Only applicable if repo_type is
                "space". If the template is recommended to be private and visibility is not explicitly set, the Space
                is created as private.

        Returns:
            [`RepoUrl`]: URL to the newly created repo. Value is a subclass of `str` containing
            attributes like `endpoint`, `repo_type` and `repo_id`.
        """
        organization, name = repo_id.split("/") if "/" in repo_id else (None, repo_id)

        path = f"{self.endpoint}/api/repos/create"

        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError("Invalid repo type")

        resolved_visibility = _resolve_repo_visibility(private=private, visibility=visibility, repo_type=repo_type)

        resolved_space_template: str | None = None
        if space_template is not None:
            if repo_type != constants.REPO_TYPE_SPACE:
                raise ValueError(f"space_template can only be used with repo_type 'space'. Got repo_type={repo_type}.")

            # space_template passed => resolve it
            all_templates = self.list_space_templates(token=token)
            for candidate in all_templates:
                if candidate.repo_id == space_template:
                    template = candidate
                    break
                if candidate.name.lower() == space_template.lower():
                    template = candidate
                    break
            else:
                raise ValueError(
                    f"Unknown Space template '{space_template}'. Expected one of {', '.join(sorted(t.name for t in all_templates))}. Use `HfApi.list_space_templates()` to list templates."
                )

            resolved_space_template = template.repo_id
            # If the chosen template is recommended to be private and the user did not explicitly set a
            # visibility, default to private (mirrors the recommendation shown in the web UI).
            if template.preferred_private and private is None and visibility is None:
                resolved_visibility = "private"
            # space_sdk can be omitted by the user, we set it following server info
            if space_sdk is not None and space_sdk != template.sdk:
                raise ValueError(
                    f"space_sdk must match the SDK of the chosen space_template. Got {space_sdk}, expected {template.sdk}."
                )
            space_sdk = template.sdk

        payload: dict[str, Any] = {"name": name, "organization": organization}
        if resolved_visibility is not None:
            payload["visibility"] = resolved_visibility
        if repo_type is not None:
            payload["type"] = repo_type
        if repo_type == "space":
            if space_sdk is None:
                raise ValueError(
                    "No space_sdk provided. `create_repo` expects space_sdk to be one"
                    f" of {constants.SPACES_SDK_TYPES} when repo_type is 'space'`"
                )
            if space_sdk not in constants.SPACES_SDK_TYPES:
                raise ValueError(f"Invalid space_sdk. Please choose one of {constants.SPACES_SDK_TYPES}.")
            payload["sdk"] = space_sdk
            if resolved_space_template is not None:
                payload["template"] = resolved_space_template

        if space_sdk is not None and repo_type != "space":
            warnings.warn("Ignoring provided space_sdk because repo_type is not 'space'.")

        space_args: list[tuple[str, str, Any]] = [
            # input arg, payload key, value
            ("space_hardware", "hardware", space_hardware),
            ("space_sleep_time", "sleepTimeSeconds", space_sleep_time),
            ("space_secrets", "secrets", space_secrets),
            ("space_variables", "variables", space_variables),
            ("space_volumes", "volumes", [v.to_dict() for v in space_volumes] if space_volumes else None),
        ]

        if repo_type == constants.REPO_TYPE_SPACE:
            for _, key, value in space_args:
                if value is not None:
                    payload[key] = value
            if space_sleep_time is not None and space_hardware == SpaceHardware.CPU_BASIC:
                warnings.warn(
                    "If your Space runs on the default 'cpu-basic' hardware, it will go to sleep if inactive for more"
                    " than 48 hours. This value is not configurable. If you don't want your Space to deactivate or if"
                    " you want to set a custom sleep time, you need to upgrade to a paid Hardware.",
                    UserWarning,
                )
        else:
            if provided_space_args := [arg for arg, _, value in space_args if value is not None]:
                warnings.warn(f"Ignoring provided {', '.join(provided_space_args)} because repo_type is not 'space'.")

        if resource_group_id is not None:
            payload["resourceGroupId"] = resource_group_id
        if region is not None:
            payload["region"] = region

        headers = self._build_hf_headers(token=token)
        while True:
            r = get_session().post(path, headers=headers, json=payload)
            if r.status_code == 409 and "Cannot create repo: another conflicting operation is in progress" in r.text:
                # Since https://github.com/huggingface/moon-landing/pull/7272 (private repo), it is not possible to
                # concurrently create repos on the Hub for a same user. This is rarely an issue, except when running
                # tests. To avoid any inconvenience, we retry to create the repo for this specific error.
                # NOTE: This could have been fixed directly in the tests, but adding it here should fix CIs for all
                # dependent libraries.
                # NOTE: If a fix is implemented server-side, we should be able to remove this retry mechanism.
                logger.debug("Create repo failed due to a concurrency issue. Retrying...")
                continue
            break

        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if exist_ok and err.response.status_code == 409:
                # Repo already exists and `exist_ok=True`
                pass
            elif exist_ok and err.response.status_code in (401, 402, 403):
                # 401 -> if JWT token without create repo scope
                # 402 -> if payment required (e.g. if Gradio/Docker Space and free user)
                # 403 -> if no write permission on the namespace
                # In all 3 cases, repo might already exist
                try:
                    self.repo_info(repo_id=repo_id, repo_type=repo_type, token=token)
                    if repo_type is None or repo_type == constants.REPO_TYPE_MODEL:
                        return RepoUrl(f"{self.endpoint}/{repo_id}")
                    return RepoUrl(f"{self.endpoint}/{constants.REPO_TYPES_URL_PREFIXES[repo_type]}{repo_id}")
                except HfHubHTTPError:
                    raise err
            else:
                raise

        d = r.json()
        return RepoUrl(d["url"], endpoint=self.endpoint)

    @validate_hf_hub_args
    def delete_repo(
        self,
        repo_id: str,
        *,
        token: str | bool | None = None,
        repo_type: str | None = None,
        missing_ok: bool = False,
    ) -> None:
        """
        Delete a repo from the HuggingFace Hub. CAUTION: this is irreversible.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model.
            missing_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if repo does not exist.

        Raises:
            [`~utils.RepositoryNotFoundError`]
              If the repository to delete from cannot be found and `missing_ok` is set to False (default).
        """
        organization, name = repo_id.split("/") if "/" in repo_id else (None, repo_id)

        path = f"{self.endpoint}/api/repos/delete"

        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError("Invalid repo type")

        json = {"name": name, "organization": organization}
        if repo_type is not None:
            json["type"] = repo_type

        headers = self._build_hf_headers(token=token)
        r = get_session().request("DELETE", path, headers=headers, json=json)
        try:
            hf_raise_for_status(r)
        except RepositoryNotFoundError:
            if not missing_ok:
                raise

    @validate_hf_hub_args
    def update_repo_settings(
        self,
        repo_id: str,
        *,
        gated: Literal["auto", "manual", False] | None = None,
        private: bool | None = None,
        visibility: RepoVisibility_T | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
    ) -> None:
        """
        Update the settings of a repository, including gated access and visibility.

        To give more control over how repos are used, the Hub allows repo authors to enable
        access requests for their repos, and also to change the visibility of the repo.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated by a /.
            gated (`Literal["auto", "manual", False]`, *optional*):
                The gated status for the repository. If set to `None` (default), the `gated` setting of the repository won't be updated.
                * "auto": The repository is gated, and access requests are automatically approved or denied based on predefined criteria.
                * "manual": The repository is gated, and access requests require manual approval.
                * False : The repository is not gated, and anyone can access it.
            private (`bool`, *optional*):
                Whether the repository should be private. Cannot be passed together with `visibility`.
            visibility (`Literal["public", "private", "protected"]`, *optional*):
                Visibility of the repository. Can be `"public"` or `"private"`, or `"protected"` for Spaces.
            token (`Union[str, bool, None]`, *optional*):
                A valid user access token (string). Defaults to the locally saved token,
                which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass False.
            repo_type (`str`, *optional*):
                The type of the repository to update settings from (`"model"`, `"dataset"` or `"space"`).
                Defaults to `"model"`.
        Raises:
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If gated is not one of "auto", "manual", or False.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If repo_type is not one of the values in constants.REPO_TYPES.
            [`~utils.HfHubHTTPError`]:
                If the request to the Hugging Face Hub API fails.
            [`~utils.RepositoryNotFoundError`]
                If the repository to download from cannot be found. This may be because it doesn't exist,
                or because it is set to `private` and you do not have access.
        """

        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL  # default repo type

        resolved_visibility = _resolve_repo_visibility(private=private, visibility=visibility, repo_type=repo_type)

        # Prepare the JSON payload for the PUT request
        payload: dict = {}

        if gated is not None:
            if gated not in ["auto", "manual", False]:
                raise ValueError(f"Invalid gated status, must be one of 'auto', 'manual', or False. Got '{gated}'.")
            payload["gated"] = gated

        if resolved_visibility is not None:
            payload["visibility"] = resolved_visibility

        if len(payload) == 0:
            raise ValueError("At least one setting must be updated.")

        # Build headers
        headers = self._build_hf_headers(token=token)

        r = get_session().put(
            url=f"{self.endpoint}/api/{repo_type}s/{repo_id}/settings",
            headers=headers,
            json=payload,
        )
        hf_raise_for_status(r)

    def assign_resource_group_item(
        self,
        resource_group_id: str,
        item_id: str,
        *,
        item_type: ResourceGroupItemType_T = "model",
        token: bool | str | None = None,
    ) -> None:
        """Assign an organization-owned item to a resource group.

        An item belongs to at most one resource group: assigning an item that is already in a group moves it to this
        one. Adding an item to a group requires the admin, write or contributor role in that group. Moving it out of
        its current group requires being an admin of that group or of the organization. Fine-grained tokens need the
        "Write to resource groups" permission on the organization.

        To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.

        Args:
            resource_group_id (`str`):
                ID of the resource group, as a 24-character hexadecimal string.
            item_id (`str`):
                ID of the item: a repo ID (`"my-org/my-model"`), a collection slug
                (`"my-org/my-collection-64f9a55bb3115b4f513ec026"`) or a blog post ID (`"my-org/my-post"`).
            item_type (`str`, *optional*):
                Type of the item. One of `"model"` (default), `"dataset"`, `"space"`, `"bucket"`, `"container"`,
                `"collection"` or `"blog"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import assign_resource_group_item
        >>> assign_resource_group_item("66980ecfc1e12a49c8f0e42d", "my-org/my-model")
        >>> assign_resource_group_item("66980ecfc1e12a49c8f0e42d", "my-org/my-data", item_type="dataset")
        ```
        """
        self._update_resource_group_item(item_id, resource_group_id, item_type=item_type, token=token)

    def unassign_resource_group_item(
        self,
        item_id: str,
        *,
        item_type: ResourceGroupItemType_T = "model",
        token: bool | str | None = None,
    ) -> None:
        """Remove an organization-owned item from its resource group.

        An item belongs to at most one resource group, so no group is needed. Requires being an admin of the item's
        group or of the organization. Fails if the item is not in a resource group.

        Args:
            item_id (`str`):
                ID of the item: a repo ID (`"my-org/my-model"`), a collection slug
                (`"my-org/my-collection-64f9a55bb3115b4f513ec026"`) or a blog post ID (`"my-org/my-post"`).
            item_type (`str`, *optional*):
                Type of the item. One of `"model"` (default), `"dataset"`, `"space"`, `"bucket"`, `"container"`,
                `"collection"` or `"blog"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import unassign_resource_group_item
        >>> unassign_resource_group_item("my-org/my-model")
        ```
        """
        self._update_resource_group_item(item_id, None, item_type=item_type, token=token)

    def _update_resource_group_item(
        self,
        item_id: str,
        resource_group_id: str | None,
        *,
        item_type: ResourceGroupItemType_T,
        token: bool | str | None,
    ) -> None:
        if item_type not in _RESOURCE_GROUP_ITEM_PATHS:
            raise ValueError(f"Invalid item type, must be one of {list(_RESOURCE_GROUP_ITEM_PATHS)}")
        path = _RESOURCE_GROUP_ITEM_PATHS[item_type]
        r = get_session().post(
            f"{self.endpoint}/api/{path}/{item_id}/resource-group",
            headers=self._build_hf_headers(token=token),
            json={"resourceGroupId": resource_group_id},
        )
        hf_raise_for_status(r)

    def move_repo(
        self,
        from_id: str,
        to_id: str,
        *,
        repo_type: str | None = None,
        token: str | bool | None = None,
    ):
        """
        Moving a repository from namespace1/repo_name1 to namespace2/repo_name2

        Note there are certain limitations. For more information about moving
        repositories, please see
        https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo.

        Args:
            from_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`. Original repository identifier.
            to_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`. Final repository identifier.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        if len(from_id.split("/")) != 2:
            raise ValueError(f"Invalid repo_id: {from_id}. It should have a namespace (:namespace:/:repo_name:)")

        if len(to_id.split("/")) != 2:
            raise ValueError(f"Invalid repo_id: {to_id}. It should have a namespace (:namespace:/:repo_name:)")

        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL  # Hub won't accept `None`.

        json = {"fromRepo": from_id, "toRepo": to_id, "type": repo_type}

        path = f"{self.endpoint}/api/repos/move"
        headers = self._build_hf_headers(token=token)
        r = get_session().post(path, headers=headers, json=json)
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as e:
            e.append_to_message(
                "\nFor additional documentation please see"
                " https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo."
            )
            raise

    @overload
    def create_commit(  # type: ignore
        self,
        repo_id: str,
        operations: Iterable[CommitOperation],
        *,
        commit_message: str,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        num_threads: int = 5,
        parent_commit: str | None = None,
        run_as_future: Literal[False] = ...,
        _hot_reload: bool | None = None,
    ) -> CommitInfo: ...

    @overload
    def create_commit(
        self,
        repo_id: str,
        operations: Iterable[CommitOperation],
        *,
        commit_message: str,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        num_threads: int = 5,
        parent_commit: str | None = None,
        run_as_future: Literal[True] = ...,
        _hot_reload: bool | None = None,
    ) -> Future[CommitInfo]: ...

    @validate_hf_hub_args
    @future_compatible
    def create_commit(
        self,
        repo_id: str,
        operations: Iterable[CommitOperation],
        *,
        commit_message: str,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        num_threads: int = 5,
        parent_commit: str | None = None,
        run_as_future: bool = False,
        _hot_reload: bool | None = None,
    ) -> CommitInfo | Future[CommitInfo]:
        """
        Creates a commit in the given repo, deleting & uploading files as needed.

        > [!WARNING]
        > The input list of `CommitOperation` will be mutated during the commit process. Do not reuse the same objects
        > for multiple commits.

        > [!WARNING]
        > `create_commit` assumes that the repo already exists on the Hub. If you get a
        > Client error 404, please make sure you are authenticated, that your token has the required permissions,
        > and that `repo_id` and `repo_type` are set correctly. If repo does not exist,
        > create it first using [`~hf_api.create_repo`].

        > [!WARNING]
        > `create_commit` is limited to 25k LFS files and a 1GB payload for regular files.

        Args:
            repo_id (`str`):
                The repository in which the commit will be created, for example:
                `"username/custom_transformers"`

            operations (`Iterable` of [`~hf_api.CommitOperation`]):
                An iterable of operations to include in the commit, either:

                    - [`~hf_api.CommitOperationAdd`] to upload a file
                    - [`~hf_api.CommitOperationDelete`] to delete a file
                    - [`~hf_api.CommitOperationCopy`] to copy a file

                Operation objects will be mutated to include information relative to the upload. Do not reuse the
                same objects for multiple commits.

            commit_message (`str`):
                The summary (first line) of the commit that will be created.

            commit_description (`str`, *optional*):
                The description of the commit that will be created

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset,
                space or kernel repo, `None` or `"model"` if uploading to a model. Default is
                `None`.

            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.

            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`.
                If `revision` is not set, PR is opened against the `"main"` branch. If
                `revision` is set and is a branch, PR is opened against this branch. If
                `revision` is set and is not a branch name (example: a commit oid), an
                `RevisionNotFoundError` is returned by the server.

            num_threads (`int`, *optional*):
                Number of concurrent threads for uploading files. Defaults to 5.
                Setting it to 2 means at most 2 files will be uploaded concurrently.

            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string.
                Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`,
                the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr`
                is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit`
                ensures the repo has not changed before committing the changes, and can be especially useful
                if the repo is updated / committed to concurrently.
            run_as_future (`bool`, *optional*):
                Whether or not to run this method in the background. Background jobs are run sequentially without
                blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects)
                object. Defaults to `False`.

        Returns:
            [`CommitInfo`] or `Future`:
                Instance of [`CommitInfo`] containing information about the newly created commit (commit hash, commit
                url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
                contain the result when executed.

        Raises:
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If commit message is empty.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If parent commit is not a valid commit OID.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If a README.md file with an invalid metadata section is committed. In this case, the commit will fail
                early, before trying to upload any file.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If `create_pr` is `True` and revision is neither `None` nor `"main"`.
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.
        """

        from ._commit_api import (
            CommitOperationAdd,
            CommitOperationCopy,
            CommitOperationDelete,
            _fetch_files_to_copy,
            _send_commit,
            _warn_on_overwriting_operations,
        )

        if parent_commit is not None and not constants.REGEX_COMMIT_OID.fullmatch(parent_commit):
            raise ValueError(
                f"`parent_commit` is not a valid commit OID. It must match the following regex: {constants.REGEX_COMMIT_OID}"
            )

        if commit_message is None or len(commit_message) == 0:
            raise ValueError("`commit_message` can't be empty, please pass a value.")

        commit_description = commit_description if commit_description is not None else ""
        repo_type = repo_type if repo_type is not None else constants.REPO_TYPE_MODEL
        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES_WITH_KERNEL}")
        unquoted_revision = revision or constants.DEFAULT_REVISION
        revision = quote(unquoted_revision, safe="")
        create_pr = create_pr if create_pr is not None else False
        _hot_reload = _hot_reload if _hot_reload is not None else False

        headers = self._build_hf_headers(token=token)

        operations = list(operations)
        additions = [op for op in operations if isinstance(op, CommitOperationAdd)]
        copies = [op for op in operations if isinstance(op, CommitOperationCopy)]
        nb_additions = len(additions)
        nb_copies = len(copies)
        nb_deletions = len(operations) - nb_additions - nb_copies

        for addition in additions:
            if addition._is_committed:
                raise ValueError(
                    f"CommitOperationAdd {addition} has already being committed and cannot be reused. Please create a"
                    " new CommitOperationAdd object if you want to create a new commit."
                )

        if repo_type != "dataset":
            for addition in additions:
                if addition.path_in_repo.endswith((".arrow", ".parquet")):
                    warnings.warn(
                        f"It seems that you are about to commit a data file ({addition.path_in_repo}) to a {repo_type}"
                        " repository. You are sure this is intended? If you are trying to upload a dataset, please"
                        " set `repo_type='dataset'` or `--repo-type=dataset` in a CLI."
                    )

        logger.debug(
            f"About to commit to the hub: {len(additions)} addition(s), {len(copies)} copy(ies) and"
            f" {nb_deletions} deletion(s)."
        )

        # If updating a README.md file, make sure the metadata format is valid
        # It's better to fail early than to fail after all the files have been uploaded.
        for addition in additions:
            if addition.path_in_repo == "README.md":
                with addition.as_file() as file:
                    content = file.read().decode()
                self._validate_yaml(content, repo_type=repo_type, token=token)
                # Skip other additions after `README.md` has been processed
                break

        # If updating twice the same file or update then delete a file in a single commit
        _warn_on_overwriting_operations(operations)

        self.preupload_lfs_files(
            repo_id=repo_id,
            additions=additions,
            token=token,
            repo_type=repo_type,
            revision=unquoted_revision,  # first-class methods take unquoted revision
            create_pr=create_pr,
            num_threads=num_threads,
            free_memory=False,  # do not remove `CommitOperationAdd.path_or_fileobj` on LFS files for "normal" users
        )

        files_to_copy = _fetch_files_to_copy(
            copies=copies,
            repo_type=repo_type,
            repo_id=repo_id,
            headers=headers,
            revision=unquoted_revision,
            endpoint=self.endpoint,
        )

        self._duplicate_lfs_files(
            repo_id=repo_id, copies=copies, files_to_copy=files_to_copy, token=token, repo_type=repo_type
        )

        # Remove no-op operations (files that have not changed), except files deleted in the same commit
        deleted_paths = {op.path_in_repo.rstrip("/") for op in operations if isinstance(op, CommitOperationDelete)}

        def _is_deleted(path: str) -> bool:
            return path in deleted_paths or any(str(parent) in deleted_paths for parent in PurePosixPath(path).parents)

        operations_without_no_op = []
        for operation in operations:
            if (
                isinstance(operation, CommitOperationAdd)
                and operation._remote_oid is not None
                and operation._remote_oid == operation._local_oid
                and not _is_deleted(operation.path_in_repo)
            ):
                # File already exists on the Hub and has not changed: we can skip it.
                logger.debug(f"Skipping upload for '{operation.path_in_repo}' as the file has not changed.")
                continue
            if (
                isinstance(operation, CommitOperationCopy)
                and operation._dest_oid is not None
                and operation._dest_oid == operation._src_oid
                and not _is_deleted(operation.path_in_repo)
            ):
                # Source and destination files are identical - skip
                logger.debug(
                    f"Skipping copy for '{operation.src_path_in_repo}' -> '{operation.path_in_repo}' as the content of the source file is the same as the destination file."
                )
                continue
            operations_without_no_op.append(operation)
        if len(operations) != len(operations_without_no_op):
            logger.info(
                f"Removing {len(operations) - len(operations_without_no_op)} file(s) from commit that have not changed."
            )

        # Return early if empty commit
        if len(operations_without_no_op) == 0:
            logger.warning("No files have been modified since last commit. Skipping to prevent empty commit.")

            # Get latest commit info
            try:
                info = self.repo_info(repo_id=repo_id, repo_type=repo_type, revision=unquoted_revision, token=token)
            except RepositoryNotFoundError as e:
                e.append_to_message(_CREATE_COMMIT_NO_REPO_ERROR_MESSAGE)
                raise

            # Return commit info based on latest commit
            url_prefix = self.endpoint
            if repo_type is not None and repo_type != constants.REPO_TYPE_MODEL:
                url_prefix = f"{url_prefix}/{repo_type}s"
            return CommitInfo(
                commit_url=f"{url_prefix}/{repo_id}/commit/{info.sha}",
                commit_message=commit_message,
                commit_description=commit_description,
                oid=info.sha,  # type: ignore
                _endpoint=self.endpoint,
            )

        try:
            commit_info = _send_commit(
                operations=operations_without_no_op,
                files_to_copy=files_to_copy,
                commit_message=commit_message,
                commit_description=commit_description,
                repo_type=repo_type,
                repo_id=repo_id,
                headers=headers,
                revision=revision,
                endpoint=self.endpoint,
                parent_commit=parent_commit,
                create_pr=create_pr,
                hot_reload=_hot_reload,
            )
        except RepositoryNotFoundError as e:
            e.append_to_message(_CREATE_COMMIT_NO_REPO_ERROR_MESSAGE)
            raise
        except RemoteEntryNotFoundError as e:
            if nb_deletions > 0 and "A file with this name doesn't exist" in str(e):
                e.append_to_message(
                    "\nMake sure to differentiate file and folder paths in delete"
                    " operations with a trailing '/' or using `is_folder=True/False`."
                )
            raise

        # Mark additions as committed (cannot be reused in another commit)
        for addition in additions:
            addition._is_committed = True

        return commit_info

    def preupload_lfs_files(
        self,
        repo_id: str,
        additions: Iterable[CommitOperationAdd],
        *,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        num_threads: int = 5,
        free_memory: bool = True,
        gitignore_content: str | None = None,
    ):
        """Pre-upload LFS files to S3 in preparation on a future commit.

        This method is useful if you are generating the files to upload on-the-fly and you don't want to store them
        in memory before uploading them all at once.

        > [!WARNING]
        > This is a power-user method. You shouldn't need to call it directly to make a normal commit.
        > Use [`create_commit`] directly instead.

        > [!WARNING]
        > Commit operations will be mutated during the process. In particular, the attached `path_or_fileobj` will be
        > removed after the upload to save memory (and replaced by an empty `bytes` object). Do not reuse the same
        > objects except to pass them to [`create_commit`]. If you don't want to remove the attached content from the
        > commit operation object, pass `free_memory=False`.

        Args:
            repo_id (`str`):
                The repository in which you will commit the files, for example: `"username/custom_transformers"`.

            additions (`Iterable` of [`CommitOperationAdd`]):
                The list of files to upload. Warning: the objects in this list will be mutated to include information
                relative to the upload. Do not reuse the same objects for multiple commits.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                The type of repository to upload to (e.g. `"model"` -default-, `"dataset"`, `"space"` or `"kernel"`).

            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.

            create_pr (`boolean`, *optional*):
                Whether or not you plan to create a Pull Request with that commit. Defaults to `False`.

            num_threads (`int`, *optional*):
                Number of concurrent threads for uploading files. Defaults to 5.
                Setting it to 2 means at most 2 files will be uploaded concurrently.

            free_memory (`bool`, *optional*, defaults to `True`):
                If `True`, the `path_or_fileobj` attribute of each `CommitOperationAdd` is replaced by an empty
                `bytes` object after upload to save memory. Set to `False` if you need to reuse the operation
                objects outside of a subsequent [`create_commit`] call.

            gitignore_content (`str`, *optional*):
                The content of the `.gitignore` file to know which files should be ignored. The order of priority
                is to first check if `gitignore_content` is passed, then check if the `.gitignore` file is present
                in the list of files to commit and finally default to the `.gitignore` file already hosted on the Hub
                (if any).

        Example:
        ```py
        >>> from huggingface_hub import CommitOperationAdd, preupload_lfs_files, create_commit, create_repo

        >>> repo_id = create_repo("test_preupload").repo_id

        # Generate and preupload LFS files one by one
        >>> operations = [] # List of all `CommitOperationAdd` objects that will be generated
        >>> for i in range(5):
        ...     content = ... # generate binary content
        ...     addition = CommitOperationAdd(path_in_repo=f"shard_{i}_of_5.bin", path_or_fileobj=content)
        ...     preupload_lfs_files(repo_id, additions=[addition]) # upload + free memory
        ...     operations.append(addition)

        # Create commit
        >>> create_commit(repo_id, operations=operations, commit_message="Commit all shards")
        ```
        """

        from ._commit_api import _fetch_upload_modes, _upload_files

        repo_type = repo_type if repo_type is not None else constants.REPO_TYPE_MODEL
        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES_WITH_KERNEL}")
        revision = quote(revision, safe="") if revision is not None else constants.DEFAULT_REVISION
        create_pr = create_pr if create_pr is not None else False
        headers = self._build_hf_headers(token=token)

        # Check if a `gitignore` file is being committed to the Hub.
        additions = list(additions)
        if gitignore_content is None:
            for addition in additions:
                if addition.path_in_repo == ".gitignore":
                    with addition.as_file() as f:
                        gitignore_content = f.read().decode()
                        break

        # Filter out already uploaded files
        new_additions = [addition for addition in additions if not addition._is_uploaded]

        # Check which new files are LFS
        # For some items, we might have already fetched the upload mode.
        additions_no_upload_mode = [addition for addition in new_additions if addition._upload_mode is None]
        if len(additions_no_upload_mode) > 0:
            try:
                _fetch_upload_modes(
                    additions=additions_no_upload_mode,
                    repo_type=repo_type,
                    repo_id=repo_id,
                    headers=headers,
                    revision=revision,
                    endpoint=self.endpoint,
                    create_pr=create_pr or False,
                    gitignore_content=gitignore_content,
                )
            except RepositoryNotFoundError as e:
                e.append_to_message(_CREATE_COMMIT_NO_REPO_ERROR_MESSAGE)
                raise

        # Filter out regular files
        new_lfs_additions = [addition for addition in new_additions if addition._upload_mode in ("lfs", "xet")]

        # Filter out files listed in .gitignore
        new_lfs_additions_to_upload = []
        for addition in new_lfs_additions:
            if addition._should_ignore:
                logger.debug(f"Skipping upload for LFS file '{addition.path_in_repo}' (ignored by gitignore file).")
            else:
                new_lfs_additions_to_upload.append(addition)
        if len(new_lfs_additions) != len(new_lfs_additions_to_upload):
            logger.info(
                f"Skipped upload for {len(new_lfs_additions) - len(new_lfs_additions_to_upload)} LFS file(s) "
                "(ignored by gitignore file)."
            )
        # If no LFS files remain to upload, keep previous behavior and log explicitly
        if len(new_lfs_additions_to_upload) == 0:
            logger.debug("No LFS files to upload.")
            return
        # Prepare upload parameters
        upload_kwargs = {
            "additions": new_lfs_additions_to_upload,
            "repo_type": repo_type,
            "repo_id": repo_id,
            "headers": headers,
            "endpoint": self.endpoint,
            # If `create_pr`, we don't want to check user permission on the revision as users with read permission
            # should still be able to create PRs even if they don't have write permission on the target branch of the
            # PR (i.e. `revision`).
            "revision": revision if not create_pr else None,
        }
        _upload_files(
            **upload_kwargs,  # type: ignore[arg-type]
            num_threads=num_threads,
            create_pr=create_pr,
        )
        for addition in new_lfs_additions_to_upload:
            addition._is_uploaded = True
            if free_memory:
                addition.path_or_fileobj = b""

    @validate_hf_hub_args
    def _duplicate_lfs_files(
        self,
        repo_id: str,
        copies: Iterable[CommitOperationCopy],
        *,
        files_to_copy: dict,
        token: str | bool | None = None,
        repo_type: str | None = None,
    ) -> None:
        """Duplicate LFS files from source repositories to the destination repository.

        This method is the equivalent of [`preupload_lfs_files`] for cross-repo copy operations. It must be called
        before [`create_commit`] to ensure that LFS files from the source repositories are available in the destination
        repository before the commit is created.

        Args:
            repo_id (`str`):
                The destination repository in which you will commit the files, for example:
                `"username/custom_transformers"`.

            copies (`Iterable` of [`CommitOperationCopy`]):
                The list of copy operations describing which files to duplicate. Only cross-repo copies (where
                `src_repo_id` is set) with LFS files will be processed. Warning: the objects in this list will be
                mutated to include information relative to the duplication. Do not reuse the same objects for multiple
                commits.

            files_to_copy (`dict`):
                Pre-fetched file info from [`_fetch_files_to_copy`]. LFS metadata is extracted from this dict instead
                of making additional API calls. Keys are `_CopySource` tuples, values are `RepoFile` (for LFS files)
                or `bytes` (for regular files).

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                The type of the destination repository (e.g. `"model"` -default-, `"dataset"` or `"space"`).
        """

        from ._commit_api import DUPLICATE_LFS_BATCH_SIZE, _CopySource

        repo_type = repo_type if repo_type is not None else constants.REPO_TYPE_MODEL
        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES_WITH_KERNEL}")
        headers = self._build_hf_headers(token=token)

        copies = list(copies)
        # Filter to cross-repo copies that haven't been duplicated yet
        cross_repo_copies = [op for op in copies if op.src_repo_id is not None and not op._is_duplicated]
        if not cross_repo_copies:
            logger.debug("No cross-repo LFS files to duplicate.")
            return

        # The /lfs-files/duplicate endpoint lives on the *source* repo and takes the destination as `target`.
        cross_repo_copies.sort(key=lambda op: (op.src_repo_id or "", op.src_repo_type or "", op.src_revision or ""))

        for (src_repo_id, src_repo_type, src_revision), group in itertools.groupby(
            cross_repo_copies, key=lambda op: (op.src_repo_id, op.src_repo_type, op.src_revision)
        ):
            operations = list(group)

            lfs_files: list[dict] = []
            seen_xet_hashes: set[str] = set()

            for op in operations:
                key = _CopySource(op.src_repo_id, op.src_repo_type, op.src_path_in_repo, op.src_revision)
                src_file = files_to_copy.get(key)
                if src_file is None or isinstance(src_file, bytes):
                    continue
                if not src_file.xet_hash:
                    raise ValueError(
                        f"Cannot duplicate LFS file '{src_file.path}' from {src_repo_type}s/{src_repo_id}: file has no xet hash."
                        f" (file: {src_file})"
                    )
                if src_file.xet_hash not in seen_xet_hashes:
                    seen_xet_hashes.add(src_file.xet_hash)
                    lfs_file = {"xetHash": src_file.xet_hash, "filename": src_file.path}
                    # Bucket and Xet V2 files have no sha256 (only accepted by Xet V2 targets)
                    if (lfs := getattr(src_file, "lfs", None)) is not None:
                        lfs_file["sha256"] = lfs.sha256
                    lfs_files.append(lfs_file)

            if not lfs_files:
                continue

            # Call the duplicate endpoint on the *source* repo, in batches
            duplicate_url = f"{self.endpoint}/api/{src_repo_type}s/{src_repo_id}/lfs-files/duplicate"
            for batch in chunk_iterable(lfs_files, DUPLICATE_LFS_BATCH_SIZE):
                response = get_session().post(
                    duplicate_url,
                    headers=headers,
                    json={"target": {"type": repo_type, "name": repo_id}, "files": list(batch)},
                )
                hf_raise_for_status(response)
                data = response.json()
                failures = data.get("failed", [])
                if failures:
                    messages = [f"  - {f.get('sha256') or f['xetHash']}: {f['error']}" for f in failures]
                    raise FileDuplicationError(
                        f"Failed to duplicate files from {src_repo_type}s/{src_repo_id} "
                        f"to {repo_type}s/{repo_id}:\n" + "\n".join(messages)
                    )

        for op in cross_repo_copies:
            op._is_duplicated = True

    @overload
    def upload_file(  # type: ignore
        self,
        *,
        path_or_fileobj: str | Path | bytes | BinaryIO,
        path_in_repo: str,
        repo_id: str,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        run_as_future: Literal[False] = ...,
        _hot_reload: bool | None = None,
    ) -> CommitInfo: ...

    @overload
    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path | bytes | BinaryIO,
        path_in_repo: str,
        repo_id: str,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        run_as_future: Literal[True] = ...,
        _hot_reload: bool | None = None,
    ) -> Future[CommitInfo]: ...

    @validate_hf_hub_args
    @future_compatible
    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path | bytes | BinaryIO,
        path_in_repo: str,
        repo_id: str,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        run_as_future: bool = False,
        _hot_reload: bool | None = None,
    ) -> CommitInfo | Future[CommitInfo]:
        """
        Upload a local file (up to 50 GB) to the given repo. The upload is done
        through a HTTP post request, and doesn't require git or git-lfs to be
        installed.

        Args:
            path_or_fileobj (`str`, `Path`, `bytes`, or `IO`):
                Path to a file on the local machine or binary data stream /
                fileobj / buffer.
            path_in_repo (`str`):
                Relative filepath in the repo, for example:
                `"checkpoints/1fec34a/weights.bin"`
            repo_id (`str`):
                The repository to which the file will be uploaded, for example:
                `"username/custom_transformers"`
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            repo_type (`str`, *optional*):
                Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset,
                space or kernel repo, `None` or `"model"` if uploading to a model. Default is
                `None`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The summary / title / first line of the generated commit
            commit_description (`str`, *optional*):
                The description of the generated commit
            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`.
                If `revision` is not set, PR is opened against the `"main"` branch. If
                `revision` is set and is a branch, PR is opened against this branch. If
                `revision` is set and is not a branch name (example: a commit oid), an
                `RevisionNotFoundError` is returned by the server.
            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported.
                If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`.
                If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`.
                Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be
                especially useful if the repo is updated / committed to concurrently.
            run_as_future (`bool`, *optional*):
                Whether or not to run this method in the background. Background jobs are run sequentially without
                blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects)
                object. Defaults to `False`.


        Returns:
            [`CommitInfo`] or `Future`:
                Instance of [`CommitInfo`] containing information about the newly created commit (commit hash, commit
                url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
                contain the result when executed.
        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.

        > [!WARNING]
        > `upload_file` assumes that the repo already exists on the Hub. If you get a
        > Client error 404, please make sure you are authenticated, that your token has the required permissions,
        > and that `repo_id` and `repo_type` are set correctly. If repo does not exist,
        > create it first using [`~hf_api.create_repo`].

        Example:

        ```python
        >>> from huggingface_hub import upload_file

        >>> with open("./local/filepath", "rb") as fobj:
        ...     upload_file(
        ...         path_or_fileobj=fobj,
        ...         path_in_repo="remote/file/path.h5",
        ...         repo_id="username/my-dataset",
        ...         repo_type="dataset",
        ...         token="my_token",
        ...     )

        >>> upload_file(
        ...     path_or_fileobj=".\\\\local\\\\file\\\\path",
        ...     path_in_repo="remote/file/path.h5",
        ...     repo_id="username/my-model",
        ...     token="my_token",
        ... )

        >>> upload_file(
        ...     path_or_fileobj=".\\\\local\\\\file\\\\path",
        ...     path_in_repo="remote/file/path.h5",
        ...     repo_id="username/my-model",
        ...     token="my_token",
        ...     create_pr=True,
        ... )
        ```
        """

        from ._commit_api import CommitOperationAdd

        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES_WITH_KERNEL}")

        commit_message = (
            commit_message if commit_message is not None else f"Upload {path_in_repo} with huggingface_hub"
        )
        operation = CommitOperationAdd(
            path_or_fileobj=path_or_fileobj,
            path_in_repo=path_in_repo,
        )

        return self.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=[operation],
            commit_message=commit_message,
            commit_description=commit_description,
            token=token,
            revision=revision,
            create_pr=create_pr,
            _hot_reload=_hot_reload,
            parent_commit=parent_commit,
        )

    @overload
    def upload_folder(  # type: ignore
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        delete_patterns: list[str] | str | None = None,
        run_as_future: Literal[False] = ...,
    ) -> CommitInfo: ...

    @overload
    def upload_folder(  # type: ignore
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        delete_patterns: list[str] | str | None = None,
        run_as_future: Literal[True] = ...,
    ) -> Future[CommitInfo]: ...

    @validate_hf_hub_args
    @future_compatible
    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        delete_patterns: list[str] | str | None = None,
        run_as_future: bool = False,
    ) -> CommitInfo | Future[CommitInfo]:
        """
        Upload a local folder to the given repo. The upload is done through a HTTP requests, and doesn't require git or
        git-lfs to be installed.

        The structure of the folder will be preserved. Files with the same name already present in the repository will
        be overwritten. Others will be left untouched.

        Use the `allow_patterns` and `ignore_patterns` arguments to specify which files to upload. These parameters
        accept either a single pattern or a list of patterns. Patterns are Standard Wildcards (globbing patterns) as
        documented [here](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/x11655.htm). If both `allow_patterns` and
        `ignore_patterns` are provided, both constraints apply.

        The Hub also applies the rules in the repository's root `.gitignore`. If the upload includes a new
        or updated `.gitignore` at the repository root, its rules apply to this upload. Otherwise, the Hub
        uses the version already in the repository. Nested `.gitignore` files have no effect.
        Any `.git/` directory is always excluded from the upload.

        Use the `delete_patterns` argument to specify remote files you want to delete. Input type is the same as for
        `allow_patterns` (see above). If `path_in_repo` is also provided, the patterns are matched against paths
        relative to this folder. For example, `upload_folder(..., path_in_repo="experiment", delete_patterns="logs/*")`
        will delete any remote file under `./experiment/logs/`. Note that the `.gitattributes` file will not be deleted
        even if it matches the patterns.

        When `hf_xet` is installed (the default), files are uploaded through a streamed pipeline: uploads start while
        the folder is still being checked against the Hub, files are hashed while being chunked for upload (single
        read pass), and large folders are automatically committed in several batches to stay below server limits
        (follow-up commits get a ` (part N)` suffix on the commit message). If the upload is interrupted, re-running
        the same call resumes it: already-committed files are skipped and already-uploaded data is deduplicated. When
        `hf_xet` is not installed, falls back to a single commit created with [`create_commit`].

        Args:
            repo_id (`str`):
                The repository to which the file will be uploaded, for example:
                `"username/custom_transformers"`
            folder_path (`str` or `Path`):
                Path to the folder to upload on the local file system
            path_in_repo (`str`, *optional*):
                Relative path of the directory in the repo, for example:
                `"checkpoints/1fec34a/results"`. Will default to the root folder of the repository.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            repo_type (`str`, *optional*):
                Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset,
                space or kernel repo, `None` or `"model"` if uploading to a model. Default is
                `None`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The summary / title / first line of the generated commit. Defaults to:
                `f"Upload {path_in_repo} with huggingface_hub"`
            commit_description (`str` *optional*):
                The description of the generated commit
            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`. The PR is always
                opened against the default branch: setting both `create_pr=True` and `revision` raises a
                `ValueError`. Note that each call with `create_pr=True` opens a new pull request: to resume an
                interrupted upload into the existing PR, re-run with `revision="refs/pr/N"` instead.
            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported.
                If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`.
                Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be
                especially useful if the repo is updated / committed to concurrently. If the upload is split into
                several commits (large folders), `parent_commit` only applies to the first one.
            allow_patterns (`list[str]` or `str`, *optional*):
                If provided, only files matching at least one pattern are uploaded.
            ignore_patterns (`list[str]` or `str`, *optional*):
                If provided, files matching any of the patterns are not uploaded.
            delete_patterns (`list[str]` or `str`, *optional*):
                If provided, remote files matching any of the patterns will be deleted from the repo while committing
                new files. This is useful if you don't know which files have already been uploaded.
                Note: to avoid discrepancies the `.gitattributes` file is not deleted even if it matches the pattern.
            run_as_future (`bool`, *optional*):
                Whether or not to run this method in the background. Background jobs are run sequentially without
                blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects)
                object. Defaults to `False`.

        Returns:
            [`CommitInfo`] or `Future`:
                Instance of [`CommitInfo`] containing information about the newly created commit (commit hash, commit
                url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
                contain the result when executed.

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >     if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >     if some parameter value is invalid

        > [!WARNING]
        > `upload_folder` assumes that the repo already exists on the Hub. If you get a Client error 404, please make
        > sure you are authenticated, that your token has the required permissions, and that `repo_id` and `repo_type`
        > are set correctly. If repo does not exist, create it first using [`~hf_api.create_repo`].

        Example:

        ```python
        # Upload checkpoints folder except the log files
        >>> upload_folder(
        ...     folder_path="local/checkpoints",
        ...     path_in_repo="remote/experiment/checkpoints",
        ...     repo_id="username/my-dataset",
        ...     repo_type="dataset",
        ...     token="my_token",
        ...     ignore_patterns="**/logs/*.txt",
        ... )

        # Upload checkpoints folder including logs while deleting existing logs from the repo
        # Useful if you don't know exactly which log files have already being pushed
        >>> upload_folder(
        ...     folder_path="local/checkpoints",
        ...     path_in_repo="remote/experiment/checkpoints",
        ...     repo_id="username/my-dataset",
        ...     repo_type="dataset",
        ...     token="my_token",
        ...     delete_patterns="**/logs/*.txt",
        ... )

        # Upload checkpoints folder while creating a PR
        >>> upload_folder(
        ...     folder_path="local/checkpoints",
        ...     path_in_repo="remote/experiment/checkpoints",
        ...     repo_id="username/my-dataset",
        ...     repo_type="dataset",
        ...     token="my_token",
        ...     create_pr=True,
        ... )
        ```
        """
        if repo_type not in constants.REPO_TYPES_WITH_KERNEL:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES_WITH_KERNEL}")
        if create_pr and revision is not None and revision != constants.DEFAULT_REVISION:
            raise ValueError(
                f"Cannot use `create_pr=True` with `revision='{revision}'`: pull requests created by"
                " `upload_folder` are always opened against the default branch. Don't set `revision` when"
                " `create_pr=True`."
            )

        # By default, upload folder to the root directory in repo.
        if path_in_repo is None:
            path_in_repo = ""

        # Do not upload .git folder
        if ignore_patterns is None:
            ignore_patterns = []
        elif isinstance(ignore_patterns, str):
            ignore_patterns = [ignore_patterns]
        ignore_patterns = [*ignore_patterns, *DEFAULT_IGNORE_PATTERNS]

        delete_operations = self._prepare_folder_deletions(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=constants.DEFAULT_REVISION if create_pr else revision,
            token=token,
            path_in_repo=path_in_repo,
            delete_patterns=delete_patterns,
        )
        add_operations = self._prepare_upload_folder_additions(
            folder_path,
            path_in_repo,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            token=token,
            repo_type=repo_type,
        )

        # Optimize operations: if some files will be overwritten, we don't need to delete them first
        if len(add_operations) > 0:
            added_paths = {op.path_in_repo for op in add_operations}
            delete_operations = [
                delete_op for delete_op in delete_operations if delete_op.path_in_repo not in added_paths
            ]
        commit_operations = delete_operations + add_operations

        commit_message = commit_message or "Upload folder using huggingface_hub"

        if is_xet_available():
            from ._upload_pipeline import pipelined_upload

            # Streamed multi-commit pipeline: uploads and commits overlap, large folders are
            # committed in adaptive batches, interrupted uploads resume by re-running.
            return pipelined_upload(
                self,
                repo_id=repo_id,
                repo_type=repo_type or constants.REPO_TYPE_MODEL,
                add_operations=add_operations,
                delete_operations=delete_operations,
                commit_message=commit_message,
                commit_description=commit_description,
                token=token,
                revision=revision,
                create_pr=create_pr or False,
                parent_commit=parent_commit,
            )

        # Legacy single-commit path (hf_xet not installed).
        if len(add_operations) > 30:
            log = logger.warning if len(add_operations) > 200 else logger.info
            log(
                "It seems you are trying to upload a large folder at once. This might take some time and then fail if "
                "the folder is too large. Installing `hf_xet` (`pip install hf_xet`) enables a more robust, resumable "
                "upload that handles large folders in multiple commits."
            )
        return self.create_commit(
            repo_type=repo_type,
            repo_id=repo_id,
            operations=commit_operations,
            commit_message=commit_message,
            commit_description=commit_description,
            token=token,
            revision=revision,
            create_pr=create_pr,
            parent_commit=parent_commit,
        )

    @validate_hf_hub_args
    def delete_file(
        self,
        path_in_repo: str,
        repo_id: str,
        *,
        token: str | bool | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
    ) -> CommitInfo:
        """
        Deletes a file in the given repo.

        Args:
            path_in_repo (`str`):
                Relative filepath in the repo, for example:
                `"checkpoints/1fec34a/weights.bin"`
            repo_id (`str`):
                The repository from which the file will be deleted, for example:
                `"username/custom_transformers"`
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if the file is in a dataset or
                space, `None` or `"model"` if in a model. Default is `None`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The summary / title / first line of the generated commit. Defaults to
                `f"Delete {path_in_repo} with huggingface_hub"`.
            commit_description (`str`, *optional*):
                The description of the generated commit
            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`.
                If `revision` is not set, PR is opened against the `"main"` branch. If
                `revision` is set and is a branch, PR is opened against this branch. If
                `revision` is set and is not a branch name (example: a commit oid), an
                `RevisionNotFoundError` is returned by the server.
            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported.
                If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`.
                If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`.
                Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be
                especially useful if the repo is updated / committed to concurrently.


        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        >     - [`~utils.RevisionNotFoundError`]
        >       If the revision to download from cannot be found.
        >     - [`~utils.EntryNotFoundError`]
        >       If the file to download cannot be found.

        """

        from ._commit_api import CommitOperationDelete

        commit_message = (
            commit_message if commit_message is not None else f"Delete {path_in_repo} with huggingface_hub"
        )

        operations = [CommitOperationDelete(path_in_repo=path_in_repo)]

        return self.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            operations=operations,
            revision=revision,
            commit_message=commit_message,
            commit_description=commit_description,
            create_pr=create_pr,
            parent_commit=parent_commit,
        )

    @validate_hf_hub_args
    def delete_files(
        self,
        repo_id: str,
        delete_patterns: list[str],
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
    ) -> CommitInfo:
        """
        Delete files from a repository on the Hub.

        If a folder path is provided, the entire folder is deleted as well as
        all files it contained.

        Args:
            repo_id (`str`):
                The repository from which the folder will be deleted, for example:
                `"username/custom_transformers"`
            delete_patterns (`list[str]`):
                List of files or folders to delete. Each string can either be
                a file path, a folder path, or a wildcard pattern. Patterns are Standard
                Wildcards (globbing patterns) as documented [here](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/x11655.htm).
                The pattern matching is based on [`fnmatch`](https://docs.python.org/3/library/fnmatch.html).
                Note that `fnmatch` matches `*` across path boundaries, unlike traditional Unix shell globbing.
                E.g. `["file.txt", "folder/", "data/*.parquet"]`
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
                to the stored token.
            repo_type (`str`, *optional*):
                Type of the repo to delete files from. Can be `"model"`,
                `"dataset"` or `"space"`. Defaults to `"model"`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The summary (first line) of the generated commit. Defaults to
                `f"Delete files using huggingface_hub"`.
            commit_description (`str`, *optional*):
                The description of the generated commit.
            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`.
                If `revision` is not set, PR is opened against the `"main"` branch. If
                `revision` is set and is a branch, PR is opened against this branch. If
                `revision` is set and is not a branch name (example: a commit oid), an
                `RevisionNotFoundError` is returned by the server.
            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported.
                If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`.
                If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`.
                Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be
                especially useful if the repo is updated / committed to concurrently.
        """
        operations = self._prepare_folder_deletions(
            repo_id=repo_id, repo_type=repo_type, delete_patterns=delete_patterns, path_in_repo="", revision=revision
        )

        if commit_message is None:
            commit_message = f"Delete files {' '.join(delete_patterns)} with huggingface_hub"

        return self.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            operations=operations,
            revision=revision,
            commit_message=commit_message,
            commit_description=commit_description,
            create_pr=create_pr,
            parent_commit=parent_commit,
        )

    @validate_hf_hub_args
    def delete_folder(
        self,
        path_in_repo: str,
        repo_id: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        commit_message: str | None = None,
        commit_description: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
    ) -> CommitInfo:
        """
        Deletes a folder in the given repo.

        Simple wrapper around [`create_commit`] method.

        Args:
            path_in_repo (`str`):
                Relative folder path in the repo, for example: `"checkpoints/1fec34a"`.
            repo_id (`str`):
                The repository from which the folder will be deleted, for example:
                `"username/custom_transformers"`
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
                to the stored token.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if the folder is in a dataset or
                space, `None` or `"model"` if in a model. Default is `None`.
            revision (`str`, *optional*):
                The git revision to commit from. Defaults to the head of the `"main"` branch.
            commit_message (`str`, *optional*):
                The summary / title / first line of the generated commit. Defaults to
                `f"Delete folder {path_in_repo} with huggingface_hub"`.
            commit_description (`str`, *optional*):
                The description of the generated commit.
            create_pr (`boolean`, *optional*):
                Whether or not to create a Pull Request with that commit. Defaults to `False`.
                If `revision` is not set, PR is opened against the `"main"` branch. If
                `revision` is set and is a branch, PR is opened against this branch. If
                `revision` is set and is not a branch name (example: a commit oid), an
                `RevisionNotFoundError` is returned by the server.
            parent_commit (`str`, *optional*):
                The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported.
                If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`.
                If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`.
                Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be
                especially useful if the repo is updated / committed to concurrently.
        """

        from ._commit_api import CommitOperationDelete

        return self.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            operations=[CommitOperationDelete(path_in_repo=path_in_repo, is_folder=True)],
            revision=revision,
            commit_message=(
                commit_message if commit_message is not None else f"Delete folder {path_in_repo} with huggingface_hub"
            ),
            commit_description=commit_description,
            create_pr=create_pr,
            parent_commit=parent_commit,
        )

    @validate_hf_hub_args
    def get_hf_file_metadata(
        self,
        *,
        url: str,
        token: bool | str | None = None,
        timeout: float | None = constants.HF_HUB_ETAG_TIMEOUT,
    ) -> HfFileMetadata:
        """Fetch metadata of a file versioned on the Hub for a given url.

        Args:
            url (`str`):
                File url, for example returned by [`hf_hub_url`].
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            timeout (`float`, *optional*, defaults to 10):
                How many seconds to wait for the server to send metadata before giving up.

        Returns:
            A [`HfFileMetadata`] object containing metadata such as location, etag, size and commit_hash.
        """

        from .file_download import get_hf_file_metadata

        if token is None:
            # Cannot do `token = token or self.token` as token can be `False`.
            token = self.token

        return get_hf_file_metadata(
            url=url,
            token=token,
            timeout=timeout,
            library_name=self.library_name,
            library_version=self.library_version,
            user_agent=self.user_agent,
            endpoint=self.endpoint,
        )

    @overload
    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        subfolder: str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        force_download: bool = False,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        token: bool | str | None = None,
        local_files_only: bool = False,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: Literal[False] = False,
    ) -> str: ...

    @overload
    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        subfolder: str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        force_download: bool = False,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        token: bool | str | None = None,
        local_files_only: bool = False,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: Literal[True],
    ) -> DryRunFileInfo: ...

    @validate_hf_hub_args
    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        subfolder: str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        force_download: bool = False,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        token: bool | str | None = None,
        local_files_only: bool = False,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: bool = False,
    ) -> str | DryRunFileInfo:
        """Download a given file if it's not already present in the local cache.

        The new cache file layout looks like this:
        - The cache directory contains one subfolder per repo_id (namespaced by repo type)
        - inside each repo folder:
            - refs is a list of the latest known revision => commit_hash pairs
            - blobs contains the actual file blobs (identified by their git-sha or sha256, depending on
            whether they're LFS files or not)
            - snapshots contains one subfolder per commit, each "commit" contains the subset of the files
            that have been resolved at that particular commit. Each filename is a symlink to the blob
            at that particular commit.

        ```
        [  96]  .
        └── [ 160]  models--julien-c--EsperBERTo-small
            ├── [ 160]  blobs
            │   ├── [321M]  403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
            │   ├── [ 398]  7cb18dc9bafbfcf74629a4b760af1b160957a83e
            │   └── [1.4K]  d7edf6bd2a681fb0175f7735299831ee1b22b812
            ├── [  96]  refs
            │   └── [  40]  main
            └── [ 128]  snapshots
                ├── [ 128]  2439f60ef33a0d46d85da5001d52aeda5b00ce9f
                │   ├── [  52]  README.md -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
                │   └── [  76]  pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
                └── [ 128]  bbc77c8132af1cc5cf678da3f1ddf2de43606d48
                    ├── [  52]  README.md -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
                    └── [  76]  pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
        ```

        If `local_dir` is provided, the file structure from the repo will be replicated in this location. When using this
        option, the `cache_dir` will not be used and a `.cache/huggingface/` folder will be created at the root of `local_dir`
        to store some metadata related to the downloaded files. While this mechanism is not as robust as the main
        cache-system, it's optimized for regularly pulling the latest version of a repository.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            filename (`str`):
                The name of the file in the repo.
            subfolder (`str`, *optional*):
                An optional value corresponding to a folder inside the repository.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if downloading from a dataset or space,
                `None` or `"model"` if downloading from a model. Default is `None`.
            revision (`str`, *optional*):
                An optional Git revision id which can be a branch name, a tag, or a
                commit hash.
            cache_dir (`str`, `Path`, *optional*):
                Path to the folder where cached files are stored.
            local_dir (`str` or `Path`, *optional*):
                If provided, the downloaded file will be placed under this directory.
            force_download (`bool`, *optional*, defaults to `False`):
                Whether the file should be downloaded even if it already exists in
                the local cache.
            etag_timeout (`float`, *optional*, defaults to `10`):
                When fetching ETag, how many seconds to wait for the server to send
                data before giving up which is passed to `httpx2.request`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            local_files_only (`bool`, *optional*, defaults to `False`):
                If `True`, avoid downloading the file and return the path to the
                local cached file if it exists.
            tqdm_class (`tqdm`, *optional*):
                If provided, overwrites the default behavior for the progress bar. Passed
                argument must inherit from `tqdm.auto.tqdm` or at least mimic its behavior.
                Defaults to the custom HF progress bar that can be disabled by setting
                `HF_HUB_DISABLE_PROGRESS_BARS` environment variable.
            dry_run (`bool`, *optional*, defaults to `False`):
                If `True`, perform a dry run without actually downloading the file. Returns a
                [`DryRunFileInfo`] object containing information about what would be downloaded.

        Returns:
            `str` or [`DryRunFileInfo`]:
                - If `dry_run=False`: Local path of file or if networking is off, last version of file cached on disk.
                - If `dry_run=True`: A [`DryRunFileInfo`] object containing download information.

        Raises:
            [`~utils.RepositoryNotFoundError`]
                If the repository to download from cannot be found. This may be because it doesn't exist,
                or because it is set to `private` and you do not have access.
            [`~utils.RevisionNotFoundError`]
                If the revision to download from cannot be found.
            [`~utils.RemoteEntryNotFoundError`]
                If the file to download cannot be found.
            [`~utils.LocalEntryNotFoundError`]
                If network is disabled or unavailable and file is not found in cache.
            [`EnvironmentError`](https://docs.python.org/3/library/exceptions.html#EnvironmentError)
                If `token=True` but the token cannot be found.
            [`OSError`](https://docs.python.org/3/library/exceptions.html#OSError)
                If ETag cannot be determined.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If some parameter value is invalid.
        """
        from .file_download import hf_hub_download

        if token is None:
            # Cannot do `token = token or self.token` as token can be `False`.
            token = self.token

        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            subfolder=subfolder,
            repo_type=repo_type,
            revision=revision,
            endpoint=self.endpoint,
            library_name=self.library_name,
            library_version=self.library_version,
            cache_dir=cache_dir,
            local_dir=local_dir,
            user_agent=self.user_agent,
            force_download=force_download,
            etag_timeout=etag_timeout,
            token=token,
            headers=self.headers,
            local_files_only=local_files_only,
            tqdm_class=cast(Any, tqdm_class),
            dry_run=dry_run,
        )

    @overload
    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        force_download: bool = False,
        token: bool | str | None = None,
        local_files_only: bool = False,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        max_workers: int = 8,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: Literal[False] = False,
    ) -> str: ...

    @overload
    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        force_download: bool = False,
        token: bool | str | None = None,
        local_files_only: bool = False,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        max_workers: int = 8,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: Literal[True],
    ) -> list[DryRunFileInfo]: ...

    @validate_hf_hub_args
    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_dir: str | Path | None = None,
        etag_timeout: float = constants.DEFAULT_ETAG_TIMEOUT,
        force_download: bool = False,
        token: bool | str | None = None,
        local_files_only: bool = False,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        max_workers: int = 8,
        tqdm_class: type[base_tqdm] | None = None,
        dry_run: bool = False,
    ) -> str | list[DryRunFileInfo]:
        """Download repo files.

        Download a whole snapshot of a repo's files at the specified revision. This is useful when you want all files from
        a repo, because you don't know which ones you will need a priori. All files are nested inside a folder in order
        to keep their actual filename relative to that folder. You can also filter which files to download using
        `allow_patterns` and `ignore_patterns`.

        If `local_dir` is provided, the file structure from the repo will be replicated in this location. When using this
        option, the `cache_dir` will not be used and a `.cache/huggingface/` folder will be created at the root of `local_dir`
        to store some metadata related to the downloaded files.While this mechanism is not as robust as the main
        cache-system, it's optimized for regularly pulling the latest version of a repository.

        An alternative would be to clone the repo but this requires git and git-lfs to be installed and properly
        configured. It is also not possible to filter which files to download when cloning a repository using git.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if downloading from a dataset or space,
                `None` or `"model"` if downloading from a model. Default is `None`.
            revision (`str`, *optional*):
                An optional Git revision id which can be a branch name, a tag, or a
                commit hash.
            cache_dir (`str`, `Path`, *optional*):
                Path to the folder where cached files are stored.
            local_dir (`str` or `Path`, *optional*):
                If provided, the downloaded files will be placed under this directory.
            etag_timeout (`float`, *optional*, defaults to `10`):
                When fetching ETag, how many seconds to wait for the server to send
                data before giving up which is passed to `httpx2.request`.
            force_download (`bool`, *optional*, defaults to `False`):
                Whether the file should be downloaded even if it already exists in the local cache.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            local_files_only (`bool`, *optional*, defaults to `False`):
                If `True`, avoid downloading the file and return the path to the
                local cached file if it exists.
            allow_patterns (`list[str]` or `str`, *optional*):
                If provided, only files matching at least one pattern are downloaded.
            ignore_patterns (`list[str]` or `str`, *optional*):
                If provided, files matching any of the patterns are not downloaded.
            max_workers (`int`, *optional*):
                Number of concurrent threads to download files (1 thread = 1 file download).
                Defaults to 8.
            tqdm_class (`tqdm`, *optional*):
                If provided, overwrites the default behavior for the progress bar. Passed
                argument must inherit from `tqdm.auto.tqdm` or at least mimic its behavior.
                Note that the `tqdm_class` is not passed to each individual download.
                Defaults to the custom HF progress bar that can be disabled by setting
                `HF_HUB_DISABLE_PROGRESS_BARS` environment variable.
            dry_run (`bool`, *optional*, defaults to `False`):
                If `True`, perform a dry run without actually downloading the files. Returns a list of
                [`DryRunFileInfo`] objects containing information about what would be downloaded.

        Returns:
            `str` or list of [`DryRunFileInfo`]:
                - If `dry_run=False`: Folder path of the repo snapshot.
                - If `dry_run=True`: A list of [`DryRunFileInfo`] objects containing download information.

        Raises:
            [`~utils.RepositoryNotFoundError`]
                If the repository to download from cannot be found. This may be because it doesn't exist,
                or because it is set to `private` and you do not have access.
            [`~utils.RevisionNotFoundError`]
                If the revision to download from cannot be found.
            [`EnvironmentError`](https://docs.python.org/3/library/exceptions.html#EnvironmentError)
                If `token=True` and the token cannot be found.
            [`OSError`](https://docs.python.org/3/library/exceptions.html#OSError) if
                ETag cannot be determined.
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                if some parameter value is invalid.
        """
        from ._snapshot_download import snapshot_download

        if token is None:
            # Cannot do `token = token or self.token` as token can be `False`.
            token = self.token

        return snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            endpoint=self.endpoint,
            cache_dir=cache_dir,
            local_dir=local_dir,
            library_name=self.library_name,
            library_version=self.library_version,
            user_agent=self.user_agent,
            etag_timeout=etag_timeout,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            max_workers=max_workers,
            tqdm_class=cast(Any, tqdm_class),
            headers=self.headers,
            dry_run=dry_run,
        )

    def get_safetensors_metadata(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: bool | str | None = None,
        timeout: float | None = constants.HF_HUB_DOWNLOAD_TIMEOUT,
    ) -> SafetensorsRepoMetadata:
        """
        Parse metadata for a safetensors repo on the Hub.

        We first check if the repo has a single safetensors file or a sharded safetensors repo. If it's a single
        safetensors file, we parse the metadata from this file. If it's a sharded safetensors repo, we parse the
        metadata from the index file and then parse the metadata from each shard.

        To parse metadata from a single safetensors file, use [`parse_safetensors_file_metadata`].
        To get every shard header of a sharded model on `main` in a single request, use [`get_sharded_safetensors_metadata`].

        For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if the file is in a dataset or space, `None` or `"model"` if in a
                model. Default is `None`.
            revision (`str`, *optional*):
                The git revision to fetch the file from. Can be a branch name, a tag, or a commit hash. Defaults to the
                head of the `"main"` branch.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            timeout (`float`, *optional*, defaults to 10):
                How many seconds to wait for the server to send data before giving up, passed to each request that
                fetches a safetensors file header. Set to `None` to disable the timeout (not recommended, as a stalled
                connection can hang the call indefinitely).

        Returns:
            [`SafetensorsRepoMetadata`]: information related to safetensors repo.

        Raises:
            [`NotASafetensorsRepoError`]
                If the repo is not a safetensors repo i.e. doesn't have either a
              `model.safetensors` or a `model.safetensors.index.json` file.
            [`SafetensorsParsingError`]
                If a safetensors file header couldn't be parsed correctly.

        Example:
            ```py
            # Parse repo with single weights file
            >>> metadata = get_safetensors_metadata("bigscience/bloomz-560m")
            >>> metadata
            SafetensorsRepoMetadata(
                metadata=None,
                sharded=False,
                weight_map={'h.0.input_layernorm.bias': 'model.safetensors', ...},
                files_metadata={'model.safetensors': SafetensorsFileMetadata(...)}
            )
            >>> metadata.files_metadata["model.safetensors"].metadata
            {'format': 'pt'}

            # Parse repo with sharded model
            >>> metadata = get_safetensors_metadata("bigscience/bloom")
            Parse safetensors files: 100%|██████████████████████████████████████████| 72/72 [00:12<00:00,  5.78it/s]
            >>> metadata
            SafetensorsRepoMetadata(metadata={'total_size': 352494542848}, sharded=True, weight_map={...}, files_metadata={...})
            >>> len(metadata.files_metadata)
            72  # All safetensors files have been fetched

            # Parse repo with sharded model
            >>> get_safetensors_metadata("runwayml/stable-diffusion-v1-5")
            NotASafetensorsRepoError: 'runwayml/stable-diffusion-v1-5' is not a safetensors repo. Couldn't find 'model.safetensors.index.json' or 'model.safetensors' files.
            ```
        """
        if self.file_exists(  # Single safetensors file => non-sharded model
            repo_id=repo_id,
            filename=constants.SAFETENSORS_SINGLE_FILE,
            repo_type=repo_type,
            revision=revision,
            token=token,
        ):
            file_metadata = self.parse_safetensors_file_metadata(
                repo_id=repo_id,
                filename=constants.SAFETENSORS_SINGLE_FILE,
                repo_type=repo_type,
                revision=revision,
                token=token,
                timeout=timeout,
            )
            return SafetensorsRepoMetadata(
                metadata=None,
                sharded=False,
                weight_map={
                    tensor_name: constants.SAFETENSORS_SINGLE_FILE for tensor_name in file_metadata.tensors.keys()
                },
                files_metadata={constants.SAFETENSORS_SINGLE_FILE: file_metadata},
            )
        elif self.file_exists(  # Multiple safetensors files => sharded with index
            repo_id=repo_id,
            filename=constants.SAFETENSORS_INDEX_FILE,
            repo_type=repo_type,
            revision=revision,
            token=token,
        ):
            # Fetch index
            index_file = self.hf_hub_download(
                repo_id=repo_id,
                filename=constants.SAFETENSORS_INDEX_FILE,
                repo_type=repo_type,
                revision=revision,
                token=token,
            )
            with open(index_file) as f:
                index = json.load(f)

            weight_map = index.get("weight_map", {})

            # Fetch metadata per shard
            files_metadata = {}

            def _parse(filename: str) -> None:
                files_metadata[filename] = self.parse_safetensors_file_metadata(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type=repo_type,
                    revision=revision,
                    token=token,
                    timeout=timeout,
                )

            from .utils import hf_thread_map
            from .utils import tqdm as hf_tqdm

            hf_thread_map(
                _parse,
                set(weight_map.values()),
                desc="Parse safetensors files",
                tqdm_class=hf_tqdm,
            )

            return SafetensorsRepoMetadata(
                metadata=index.get("metadata", None),
                sharded=True,
                weight_map=weight_map,
                files_metadata=files_metadata,
            )
        else:
            # Not a safetensors repo
            raise NotASafetensorsRepoError(
                f"'{repo_id}' is not a safetensors repo. Couldn't find '{constants.SAFETENSORS_INDEX_FILE}' or '{constants.SAFETENSORS_SINGLE_FILE}' files."
            )

    def get_sharded_safetensors_metadata(
        self,
        repo_id: str,
        *,
        filename: str = constants.SAFETENSORS_INDEX_FILE,
        token: bool | str | None = None,
        timeout: float | None = constants.HF_HUB_DOWNLOAD_TIMEOUT,
    ) -> SafetensorsRepoMetadata:
        """
        Get the metadata of every shard of a sharded safetensors model on `main` from the Hub in a single request,
        instead of [`get_safetensors_metadata`] parsing each shard header. Hugging Face Hub only.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            filename (`str`, *optional*):
                Path of the safetensors index file in the repo. Defaults to `"model.safetensors.index.json"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            timeout (`float`, *optional*, defaults to 10):
                How many seconds to wait for the server to send data before giving up. Set to `None` to disable the
                timeout (not recommended, as a stalled connection can hang the call indefinitely).

        Returns:
            [`SafetensorsRepoMetadata`]: the same metadata as [`get_safetensors_metadata`].

        Example:
            ```py
            >>> metadata = get_sharded_safetensors_metadata("HuggingFaceH4/zephyr-7b-beta")
            >>> len(metadata.files_metadata)
            8
            ```
        """
        response = get_session().get(
            f"{self.endpoint}/api/models/{repo_id}/safetensors-metadata/{quote(filename, safe='/')}",
            headers=self._build_hf_headers(token=token),
            timeout=timeout,
        )
        hf_raise_for_status(response)
        content = response.json()
        context_msg = f"repo '{repo_id}', revision '{constants.DEFAULT_REVISION}'"
        files_metadata = {
            shard: _safetensors_file_metadata_from_header(header, shard, context_msg)
            for shard, header in content["headers"].items()
        }
        return SafetensorsRepoMetadata(
            metadata=content["index"].get("metadata"),
            sharded=True,
            # The response leaves out the index's weight_map, which repeats the tensor names of the shard headers
            weight_map={
                tensor: shard for shard, file_metadata in files_metadata.items() for tensor in file_metadata.tensors
            },
            files_metadata=files_metadata,
        )

    def parse_safetensors_file_metadata(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: bool | str | None = None,
        timeout: float | None = constants.HF_HUB_DOWNLOAD_TIMEOUT,
    ) -> SafetensorsFileMetadata:
        """
        Parse metadata from a safetensors file on the Hub.

        To parse metadata from all safetensors files in a repo at once, use [`get_safetensors_metadata`].

        For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

        Args:
            repo_id (`str`):
                A user or an organization name and a repo name separated by a `/`.
            filename (`str`):
                The name of the file in the repo.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if the file is in a dataset or space, `None` or `"model"` if in a
                model. Default is `None`.
            revision (`str`, *optional*):
                The git revision to fetch the file from. Can be a branch name, a tag, or a commit hash. Defaults to the
                head of the `"main"` branch.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            timeout (`float`, *optional*, defaults to 10):
                How many seconds to wait for the server to send data before giving up. Set to `None` to disable the
                timeout (not recommended, as a stalled connection can hang the call indefinitely).

        Returns:
            [`SafetensorsFileMetadata`]: information related to a safetensors file.

        Raises:
            [`NotASafetensorsRepoError`]:
                If the repo is not a safetensors repo i.e. doesn't have either a
              `model.safetensors` or a `model.safetensors.index.json` file.
            [`SafetensorsParsingError`]:
                If a safetensors file header couldn't be parsed correctly.
        """

        from .file_download import hf_hub_url

        url = hf_hub_url(
            repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision, endpoint=self.endpoint
        )
        _headers = self._build_hf_headers(token=token)

        context_msg = f"repo '{repo_id}', revision '{revision or constants.DEFAULT_REVISION}'"

        # 1. Fetch first 100kb
        # Empirically, 97% of safetensors files have a metadata size < 100kb (over the top 1000 models on the Hub).
        # We assume fetching 100kb is faster than making 2 GET requests. Therefore we always fetch the first 100kb to
        # avoid the 2nd GET in most cases.
        # See https://github.com/huggingface/huggingface_hub/pull/1855#discussion_r1404286419.
        response = get_session().get(url, headers={**_headers, "range": "bytes=0-100000"}, timeout=timeout)
        hf_raise_for_status(response)

        # 2. Parse and validate metadata size using shared helper
        metadata_size = _get_safetensors_metadata_size(response.content[:8], filename, context_msg)

        # 3.a. Get metadata from payload, if fully contained in the response (minus the 8-byte size prefix)
        if metadata_size <= len(response.content) - 8:
            metadata_as_bytes = response.content[8 : 8 + metadata_size]
        else:  # 3.b. Request full metadata
            response = get_session().get(
                url, headers={**_headers, "range": f"bytes=8-{metadata_size + 7}"}, timeout=timeout
            )
            hf_raise_for_status(response)
            metadata_as_bytes = response.content

        # 4. Parse json header using shared helper
        return _parse_safetensors_header(metadata_as_bytes, filename, context_msg)

    @validate_hf_hub_args
    def create_branch(
        self,
        repo_id: str,
        *,
        branch: str,
        revision: str | None = None,
        token: bool | str | None = None,
        repo_type: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        """
        Create a new branch for a repo on the Hub, starting from the specified revision (defaults to `main`).
        To find a revision suiting your needs, you can use [`list_repo_refs`] or [`list_repo_commits`].

        Args:
            repo_id (`str`):
                The repository in which the branch will be created.
                Example: `"user/my-cool-model"`.

            branch (`str`):
                The name of the branch to create.

            revision (`str`, *optional*):
                The git revision to create the branch from. It can be a branch name or
                the OID/SHA of a commit, as a hexadecimal string. Defaults to the head
                of the `"main"` branch.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if creating a branch on a dataset or
                space, `None` or `"model"` if tagging a model. Default is `None`.

            exist_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if branch already exists.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.
            [`~utils.BadRequestError`]:
                If invalid reference for a branch. Ex: `refs/pr/5` or 'refs/foo/bar'.
            [`~utils.HfHubHTTPError`]:
                If the branch already exists on the repo (error 409) and `exist_ok` is
                set to `False`.
        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        branch = quote(branch, safe="")

        # Prepare request
        branch_url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/branch/{branch}"
        headers = self._build_hf_headers(token=token)
        payload = {}
        if revision is not None:
            payload["startingPoint"] = revision

        # Create branch
        response = get_session().post(url=branch_url, headers=headers, json=payload)
        try:
            hf_raise_for_status(response)
        except HfHubHTTPError as e:
            if exist_ok and e.response.status_code == 409:
                return
            elif exist_ok and e.response.status_code == 403:
                # No write permission on the namespace but branch might already exist
                try:
                    refs = self.list_repo_refs(repo_id=repo_id, repo_type=repo_type, token=token)
                    for branch_ref in refs.branches:
                        if branch_ref.name == branch:
                            return  # Branch already exists => do not raise
                except HfHubHTTPError:
                    pass  # We raise the original error if the branch does not exist
            raise

    @validate_hf_hub_args
    def delete_branch(
        self,
        repo_id: str,
        *,
        branch: str,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> None:
        """
        Delete a branch from a repo on the Hub.

        Args:
            repo_id (`str`):
                The repository in which a branch will be deleted.
                Example: `"user/my-cool-model"`.

            branch (`str`):
                The name of the branch to delete.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if creating a branch on a dataset or
                space, `None` or `"model"` if tagging a model. Default is `None`.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.
            [`~utils.HfHubHTTPError`]:
                If trying to delete a protected branch. Ex: `main` cannot be deleted.
            [`~utils.HfHubHTTPError`]:
                If trying to delete a branch that does not exist.

        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        branch = quote(branch, safe="")

        # Prepare request
        branch_url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/branch/{branch}"
        headers = self._build_hf_headers(token=token)

        # Delete branch
        response = get_session().delete(url=branch_url, headers=headers)
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def create_tag(
        self,
        repo_id: str,
        *,
        tag: str,
        tag_message: str | None = None,
        revision: str | None = None,
        token: bool | str | None = None,
        repo_type: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        """
        Tag a given commit of a repo on the Hub.

        Args:
            repo_id (`str`):
                The repository in which a commit will be tagged.
                Example: `"user/my-cool-model"`.

            tag (`str`):
                The name of the tag to create.

            tag_message (`str`, *optional*):
                The description of the tag to create.

            revision (`str`, *optional*):
                The git revision to tag. It can be a branch name or the OID/SHA of a
                commit, as a hexadecimal string. Shorthands (7 first characters) are
                also supported. Defaults to the head of the `"main"` branch.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if tagging a dataset or
                space, `None` or `"model"` if tagging a model. Default is
                `None`.

            exist_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if tag already exists.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.
            [`~utils.RevisionNotFoundError`]:
                If revision is not found (error 404) on the repo.
            [`~utils.HfHubHTTPError`]:
                If the branch already exists on the repo (error 409) and `exist_ok` is
                set to `False`.
        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        revision = quote(revision, safe="") if revision is not None else constants.DEFAULT_REVISION

        # Prepare request
        tag_url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/tag/{revision}"
        headers = self._build_hf_headers(token=token)
        payload = {"tag": tag}
        if tag_message is not None:
            payload["message"] = tag_message

        # Tag
        response = get_session().post(url=tag_url, headers=headers, json=payload)
        try:
            hf_raise_for_status(response)
        except HfHubHTTPError as e:
            if not (e.response.status_code == 409 and exist_ok):
                raise

    @validate_hf_hub_args
    def delete_tag(
        self,
        repo_id: str,
        *,
        tag: str,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> None:
        """
        Delete a tag from a repo on the Hub.

        Args:
            repo_id (`str`):
                The repository in which a tag will be deleted.
                Example: `"user/my-cool-model"`.

            tag (`str`):
                The name of the tag to delete.

            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if tagging a dataset or space, `None` or
                `"model"` if tagging a model. Default is `None`.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If repository is not found (error 404): wrong repo_id/repo_type, private
                but not authenticated or repo does not exist.
            [`~utils.RevisionNotFoundError`]:
                If tag is not found.
        """
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        tag = quote(tag, safe="")

        # Prepare request
        tag_url = f"{self.endpoint}/api/{repo_type}s/{repo_id}/tag/{tag}"
        headers = self._build_hf_headers(token=token)

        # Un-tag
        response = get_session().delete(url=tag_url, headers=headers)
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def get_full_repo_name(
        self,
        model_id: str,
        *,
        organization: str | None = None,
        token: bool | str | None = None,
    ):
        """
        Returns the repository name for a given model ID and optional
        organization.

        Args:
            model_id (`str`):
                The name of the model.
            organization (`str`, *optional*):
                If passed, the repository name will be in the organization
                namespace instead of the user namespace.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `str`: The repository name in the user's namespace
            ({username}/{model_id}) if no organization is passed, and under the
            organization namespace ({organization}/{model_id}) otherwise.
        """
        if organization is None:
            if "/" in model_id:
                username = model_id.split("/")[0]
            else:
                username = self.whoami(token=token)["name"]  # type: ignore
            return f"{username}/{model_id}"
        else:
            return f"{organization}/{model_id}"

    @validate_hf_hub_args
    def get_repo_discussions(
        self,
        repo_id: str,
        *,
        author: str | None = None,
        discussion_type: constants.DiscussionTypeFilter | None = None,
        discussion_status: constants.DiscussionStatusFilter | None = None,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> Iterator[Discussion]:
        """
        Fetches Discussions and Pull Requests for the given repo.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            author (`str`, *optional*):
                Pass a value to filter by discussion author. `None` means no filter.
                Default is `None`.
            discussion_type (`str`, *optional*):
                Set to `"pull_request"` to fetch only pull requests, `"discussion"`
                to fetch only discussions. Set to `"all"` or `None` to fetch both.
                Default is `None`.
            discussion_status (`str`, *optional*):
                Set to `"open"` (respectively `"closed"`) to fetch only open
                (respectively closed) discussions. Set to `"all"` or `None`
                to fetch both.
                Default is `None`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if fetching from a dataset or
                space, `None` or `"model"` if fetching from a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterator[Discussion]`: An iterator of [`Discussion`] objects.

        Example:
            Collecting all discussions of a repo in a list:

            ```python
            >>> from huggingface_hub import get_repo_discussions
            >>> discussions_list = list(get_repo_discussions(repo_id="bert-base-uncased"))
            ```

            Iterating over discussions of a repo:

            ```python
            >>> from huggingface_hub import get_repo_discussions
            >>> for discussion in get_repo_discussions(repo_id="bert-base-uncased"):
            ...     print(discussion.num, discussion.title)
            ```
        """
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        if discussion_type is not None and discussion_type not in constants.DISCUSSION_TYPES:
            raise ValueError(f"Invalid discussion_type, must be one of {constants.DISCUSSION_TYPES}")
        if discussion_status is not None and discussion_status not in constants.DISCUSSION_STATUS:
            raise ValueError(f"Invalid discussion_status, must be one of {constants.DISCUSSION_STATUS}")

        headers = self._build_hf_headers(token=token)
        path = f"{self.endpoint}/api/{repo_type}s/{repo_id}/discussions"

        params: dict[str, str | int] = {}
        if discussion_type is not None:
            params["type"] = discussion_type
        if discussion_status is not None:
            params["status"] = discussion_status
        if author is not None:
            params["author"] = author

        def _fetch_discussion_page(page_index: int):
            params["p"] = page_index
            resp = get_session().get(path, headers=headers, params=params)
            hf_raise_for_status(resp)
            paginated_discussions = resp.json()
            total = paginated_discussions["count"]
            start = paginated_discussions["start"]
            discussions = paginated_discussions["discussions"]
            has_next = (start + len(discussions)) < total
            return discussions, has_next

        has_next, page_index = True, 0

        while has_next:
            discussions, has_next = _fetch_discussion_page(page_index=page_index)
            for discussion in discussions:
                yield Discussion(
                    title=discussion["title"],
                    num=discussion["num"],
                    author=discussion.get("author", {}).get("name", "deleted"),
                    created_at=parse_datetime(discussion["createdAt"]),
                    status=discussion["status"],
                    repo_id=discussion["repo"]["name"],
                    repo_type=discussion["repo"]["type"],
                    is_pull_request=discussion["isPullRequest"],
                    endpoint=self.endpoint,
                )
            page_index = page_index + 1

    @validate_hf_hub_args
    def get_discussion_details(
        self,
        repo_id: str,
        discussion_num: int,
        *,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> DiscussionWithDetails:
        """Fetches a Discussion's / Pull Request 's details from the Hub.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns: [`DiscussionWithDetails`]

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        if not isinstance(discussion_num, int) or discussion_num <= 0:
            raise ValueError("Invalid discussion_num, must be a positive integer")
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        path = f"{self.endpoint}/api/{repo_type}s/{repo_id}/discussions/{discussion_num}"
        headers = self._build_hf_headers(token=token)
        resp = get_session().get(path, params={"diff": "1"}, headers=headers)
        hf_raise_for_status(resp)

        discussion_details = resp.json()
        is_pull_request = discussion_details["isPullRequest"]

        target_branch = discussion_details["changes"]["base"] if is_pull_request else None
        conflicting_files = discussion_details["filesWithConflicts"] if is_pull_request else None
        merge_commit_oid = discussion_details["changes"].get("mergeCommitId", None) if is_pull_request else None
        diff_url = (
            fix_hf_endpoint_in_url(discussion_details["diffUrl"], endpoint=self.endpoint)
            if discussion_details.get("diffUrl")
            else None
        )

        return DiscussionWithDetails(
            title=discussion_details["title"],
            num=discussion_details["num"],
            author=discussion_details.get("author", {}).get("name", "deleted"),
            created_at=parse_datetime(discussion_details["createdAt"]),
            status=discussion_details["status"],
            repo_id=discussion_details["repo"]["name"],
            repo_type=discussion_details["repo"]["type"],
            is_pull_request=discussion_details["isPullRequest"],
            events=[deserialize_event(evt) for evt in discussion_details["events"]],
            conflicting_files=conflicting_files,
            target_branch=target_branch,
            merge_commit_oid=merge_commit_oid,
            diff=discussion_details.get("diff"),
            diff_url=diff_url,
            endpoint=self.endpoint,
        )

    @validate_hf_hub_args
    def create_discussion(
        self,
        repo_id: str,
        title: str,
        *,
        token: bool | str | None = None,
        description: str | None = None,
        repo_type: str | None = None,
        pull_request: bool = False,
    ) -> DiscussionWithDetails:
        """Creates a Discussion or Pull Request.

        Pull Requests created programmatically will be in `"draft"` status.

        Creating a Pull Request with changes can also be done at once with [`HfApi.create_commit`].

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            title (`str`):
                The title of the discussion. It can be up to 200 characters long,
                and must be at least 3 characters long. Leading and trailing whitespaces
                will be stripped.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            description (`str`, *optional*):
                An optional description for the Pull Request.
                Defaults to `"Discussion opened with the huggingface_hub Python library"`
            pull_request (`bool`, *optional*):
                Whether to create a Pull Request or discussion. If `True`, creates a Pull Request.
                If `False`, creates a discussion. Defaults to `False`.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.

        Returns: [`DiscussionWithDetails`]

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access."""
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        if description is not None:
            description = description.strip()
        description = (
            description
            if description
            else (
                f"{'Pull Request' if pull_request else 'Discussion'} opened with the"
                " [huggingface_hub Python"
                " library](https://huggingface.co/docs/huggingface_hub)"
            )
        )

        headers = self._build_hf_headers(token=token)
        resp = get_session().post(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/discussions",
            json={
                "title": title.strip(),
                "description": description,
                "pullRequest": pull_request,
            },
            headers=headers,
        )
        hf_raise_for_status(resp)
        num = resp.json()["num"]
        return self.get_discussion_details(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=num,
            token=token,
        )

    @validate_hf_hub_args
    def create_pull_request(
        self,
        repo_id: str,
        title: str,
        *,
        token: bool | str | None = None,
        description: str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionWithDetails:
        """Creates a Pull Request . Pull Requests created programmatically will be in `"draft"` status.

        Creating a Pull Request with changes can also be done at once with [`HfApi.create_commit`];

        This is a wrapper around [`HfApi.create_discussion`].

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            title (`str`):
                The title of the discussion. It can be up to 200 characters long,
                and must be at least 3 characters long. Leading and trailing whitespaces
                will be stripped.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            description (`str`, *optional*):
                An optional description for the Pull Request.
                Defaults to `"Discussion opened with the huggingface_hub Python library"`
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.

        Returns: [`DiscussionWithDetails`]

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access."""
        return self.create_discussion(
            repo_id=repo_id,
            title=title,
            token=token,
            description=description,
            repo_type=repo_type,
            pull_request=True,
        )

    def _post_discussion_changes(
        self,
        *,
        repo_id: str,
        discussion_num: int,
        resource: str,
        body: dict | None = None,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> httpx2.Response:
        """Internal utility to POST changes to a Discussion or Pull Request"""
        if not isinstance(discussion_num, int) or discussion_num <= 0:
            raise ValueError("Invalid discussion_num, must be a positive integer")
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        repo_id = f"{repo_type}s/{repo_id}"

        path = f"{self.endpoint}/api/{repo_id}/discussions/{discussion_num}/{resource}"

        headers = self._build_hf_headers(token=token)
        resp = get_session().post(path, headers=headers, json=body)
        hf_raise_for_status(resp)
        return resp

    @validate_hf_hub_args
    def comment_discussion(
        self,
        repo_id: str,
        discussion_num: int,
        comment: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionComment:
        """Creates a new comment on the given Discussion.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            comment (`str`):
                The content of the comment to create. Comments support markdown formatting.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionComment`]: the newly created comment


        Examples:
            ```python

            >>> comment = \"\"\"
            ... Hello @otheruser!
            ...
            ... # This is a title
            ...
            ... **This is bold**, *this is italic* and ~this is strikethrough~
            ... And [this](http://url) is a link
            ... \"\"\"

            >>> HfApi().comment_discussion(
            ...     repo_id="username/repo_name",
            ...     discussion_num=34,
            ...     comment=comment
            ... )
            # DiscussionComment(id='deadbeef0000000', type='comment', ...)

            ```

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        resp = self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource="comment",
            body={"comment": comment},
        )
        return deserialize_event(resp.json()["newMessage"])  # type: ignore

    @validate_hf_hub_args
    def rename_discussion(
        self,
        repo_id: str,
        discussion_num: int,
        new_title: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionTitleChange:
        """Renames a Discussion.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            new_title (`str`):
                The new title for the discussion
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionTitleChange`]: the title change event


        Examples:
            ```python
            >>> new_title = "New title, fixing a typo"
            >>> HfApi().rename_discussion(
            ...     repo_id="username/repo_name",
            ...     discussion_num=34,
            ...     new_title=new_title
            ... )
            # DiscussionTitleChange(id='deadbeef0000000', type='title-change', ...)

            ```

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        resp = self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource="title",
            body={"title": new_title},
        )
        return deserialize_event(resp.json()["newTitle"])  # type: ignore

    @validate_hf_hub_args
    def change_discussion_status(
        self,
        repo_id: str,
        discussion_num: int,
        new_status: Literal["open", "closed"],
        *,
        token: bool | str | None = None,
        comment: str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionStatusChange:
        """Closes or re-opens a Discussion or Pull Request.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            new_status (`str`):
                The new status for the discussion, either `"open"` or `"closed"`.
            comment (`str`, *optional*):
                An optional comment to post with the status change.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionStatusChange`]: the status change event


        Examples:
            ```python
            >>> HfApi().change_discussion_status(
            ...     repo_id="username/repo_name",
            ...     discussion_num=34,
            ...     new_status="closed"
            ... )
            # DiscussionStatusChange(id='deadbeef0000000', type='status-change', ...)

            ```

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        if new_status not in ["open", "closed"]:
            raise ValueError("Invalid status, valid statuses are: 'open' and 'closed'")
        body: dict[str, str] = {"status": new_status}
        if comment and comment.strip():
            body["comment"] = comment.strip()
        resp = self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource="status",
            body=body,
        )
        return deserialize_event(resp.json()["newStatus"])  # type: ignore

    @validate_hf_hub_args
    def merge_pull_request(
        self,
        repo_id: str,
        discussion_num: int,
        *,
        token: bool | str | None = None,
        comment: str | None = None,
        repo_type: str | None = None,
    ):
        """Merges a Pull Request.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            comment (`str`, *optional*):
                An optional comment to post with the status change.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionStatusChange`]: the status change event

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource="merge",
            body={"comment": comment.strip()} if comment and comment.strip() else None,
        )

    @validate_hf_hub_args
    def edit_discussion_comment(
        self,
        repo_id: str,
        discussion_num: int,
        comment_id: str,
        new_content: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionComment:
        """Edits a comment on a Discussion / Pull Request.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            comment_id (`str`):
                The ID of the comment to edit.
            new_content (`str`):
                The new content of the comment. Comments support markdown formatting.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionComment`]: the edited comment

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        resp = self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource=f"comment/{comment_id.lower()}/edit",
            body={"content": new_content},
        )
        return deserialize_event(resp.json()["updatedComment"])  # type: ignore

    @validate_hf_hub_args
    def hide_discussion_comment(
        self,
        repo_id: str,
        discussion_num: int,
        comment_id: str,
        *,
        token: bool | str | None = None,
        repo_type: str | None = None,
    ) -> DiscussionComment:
        """Hides a comment on a Discussion / Pull Request.

        > [!WARNING]
        > Hidden comments' content cannot be retrieved anymore. Hiding a comment is irreversible.

        Args:
            repo_id (`str`):
                A namespace (user or an organization) and a repo name separated
                by a `/`.
            discussion_num (`int`):
                The number of the Discussion or Pull Request . Must be a strictly positive integer.
            comment_id (`str`):
                The ID of the comment to edit.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if uploading to a dataset or
                space, `None` or `"model"` if uploading to a model. Default is
                `None`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`DiscussionComment`]: the hidden comment

        > [!TIP]
        > Raises the following errors:
        >
        >     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
        >       if the HuggingFace API returned an error
        >     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
        >       if some parameter value is invalid
        >     - [`~utils.RepositoryNotFoundError`]
        >       If the repository to download from cannot be found. This may be because it doesn't exist,
        >       or because it is set to `private` and you do not have access.
        """
        warnings.warn(
            "Hidden comments' content cannot be retrieved anymore. Hiding a comment is irreversible.",
            UserWarning,
        )
        resp = self._post_discussion_changes(
            repo_id=repo_id,
            repo_type=repo_type,
            discussion_num=discussion_num,
            token=token,
            resource=f"comment/{comment_id.lower()}/hide",
        )
        return deserialize_event(resp.json()["updatedComment"])  # type: ignore

    @validate_hf_hub_args
    def upload_attachment(self, path: str | Path, *, token: bool | str | None = None) -> str:
        """Uploads an image, video or audio file to the Hub and returns its URL.

        This is what the Hub web editor does when you drag a file into a Discussion or Pull Request comment box. Embed
        the returned URL in a description or a comment: `![alt text](url)` for an image, the bare URL for a video and
        `<audio controls src="url"></audio>` for an audio file.

        Args:
            path (`str` or `Path`):
                Path to the file to upload. Supported formats are PNG, JPEG, GIF, WebP, MP4, MOV, WebM, MP3 and WAV.
                Files must be smaller than 10MB (50MB for videos).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                The token needs the `discussion.write` permission. To upload anonymously, pass `False`.

        Returns:
            `str`: the URL of the uploaded file.

        Raises:
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
                If the file format is not supported.

        Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> url = api.upload_attachment("screenshot.png")
            >>> api.create_discussion("username/my-model", title="Rendering bug", description=f"![screenshot]({url})")
            ```
        """
        path = Path(path)
        content_type = _ATTACHMENT_CONTENT_TYPES.get(path.suffix.lower())
        if content_type is None:
            raise ValueError(f"Cannot upload '{path}': supported formats are {', '.join(_ATTACHMENT_CONTENT_TYPES)}.")
        headers = self._build_hf_headers(token=token)
        headers["Content-Type"] = content_type
        resp = get_session().post(f"{self.endpoint}/uploads", headers=headers, content=path.read_bytes())
        hf_raise_for_status(resp)
        return resp.text.strip()

    @validate_hf_hub_args
    def add_space_secret(
        self,
        repo_id: str,
        key: str,
        value: str,
        *,
        description: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """Adds or updates a secret in a Space.

        Secrets allow to set secret keys or tokens to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            key (`str`):
                Secret key. Example: `"GITHUB_API_KEY"`
            value (`str`):
                Secret value. Example: `"your_github_api_key"`.
            description (`str`, *optional*):
                Secret description. Example: `"Github API key to access the Github API"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        payload = {"key": key, "value": value}
        if description is not None:
            payload["description"] = description
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/secrets",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)

    @validate_hf_hub_args
    def delete_space_secret(self, repo_id: str, key: str, *, token: bool | str | None = None) -> None:
        """Deletes a secret from a Space.

        Secrets allow to set secret keys or tokens to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            key (`str`):
                Secret key. Example: `"GITHUB_API_KEY"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        r = get_session().request(
            "DELETE",
            f"{self.endpoint}/api/spaces/{repo_id}/secrets",
            headers=self._build_hf_headers(token=token),
            json={"key": key},
        )
        hf_raise_for_status(r)

    @validate_hf_hub_args
    def get_space_secrets(self, repo_id: str, *, token: bool | str | None = None) -> dict[str, SpaceSecret]:
        """Gets all secrets from a Space.

        Secret values are write-only and cannot be read back. Only the key, description, and last update time
        are returned.

        Secrets allow to set secret keys or tokens to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

        Args:
            repo_id (`str`):
                ID of the repo to query. Example: `"bigcode/in-the-stack"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `dict[str, SpaceSecret]`: Dictionary of [`SpaceSecret`] objects keyed by secret name.

        Example:
        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> api.get_space_secrets("username/my-space")
        {'HF_TOKEN': SpaceSecret(key='HF_TOKEN', description='...', updated_at=datetime.datetime(...))}
        ```
        """
        r = get_session().get(
            f"{self.endpoint}/api/spaces/{repo_id}/secrets",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        return {k: SpaceSecret(k, v) for k, v in r.json().items()}

    @validate_hf_hub_args
    def get_space_variables(self, repo_id: str, *, token: bool | str | None = None) -> dict[str, SpaceVariable]:
        """Gets all variables from a Space.

        Variables allow to set environment variables to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets

        Args:
            repo_id (`str`):
                ID of the repo to query. Example: `"bigcode/in-the-stack"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        r = get_session().get(
            f"{self.endpoint}/api/spaces/{repo_id}/variables",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        return {k: SpaceVariable(k, v) for k, v in r.json().items()}

    @validate_hf_hub_args
    def add_space_variable(
        self,
        repo_id: str,
        key: str,
        value: str,
        *,
        description: str | None = None,
        token: bool | str | None = None,
    ) -> dict[str, SpaceVariable]:
        """Adds or updates a variable in a Space.

        Variables allow to set environment variables to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            key (`str`):
                Variable key. Example: `"MODEL_REPO_ID"`
            value (`str`):
                Variable value. Example: `"the_model_repo_id"`.
            description (`str`):
                Description of the variable. Example: `"Model Repo ID of the implemented model"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        payload = {"key": key, "value": value}
        if description is not None:
            payload["description"] = description
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/variables",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)
        return {k: SpaceVariable(k, v) for k, v in r.json().items()}

    @validate_hf_hub_args
    def delete_space_variable(
        self, repo_id: str, key: str, *, token: bool | str | None = None
    ) -> dict[str, SpaceVariable]:
        """Deletes a variable from a Space.

        Variables allow to set environment variables to a Space without hardcoding them.
        For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            key (`str`):
                Variable key. Example: `"MODEL_REPO_ID"`
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        r = get_session().request(
            "DELETE",
            f"{self.endpoint}/api/spaces/{repo_id}/variables",
            headers=self._build_hf_headers(token=token),
            json={"key": key},
        )
        hf_raise_for_status(r)
        return {k: SpaceVariable(k, v) for k, v in r.json().items()}

    @validate_hf_hub_args
    def get_space_runtime(self, repo_id: str, *, token: bool | str | None = None) -> SpaceRuntime:
        """Gets runtime information about a Space.

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        Returns:
            [`SpaceRuntime`]: Runtime information about a Space including Space stage and hardware.
        """
        r = get_session().get(
            f"{self.endpoint}/api/spaces/{repo_id}/runtime", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    def list_spaces_hardware(self, token: bool | str | None = None) -> list[JobHardwareInfo]:
        """List available hardware options for Spaces.

        Returns:
            `list[JobHardwareInfo]`: A list of available hardware configurations.

        Example:

        ```python
        >>> from huggingface_hub import list_spaces_hardware
        >>> hardware_list = list_spaces_hardware()
        >>> hardware_list[0]
        JobHardwareInfo(name='cpu-basic', pretty_name='CPU Basic', cpu='2 vCPU', ram='16 GB', ...)
        >>> hardware_list[0].name
        'cpu-basic'
        ```
        """
        response = get_session().get(
            f"{self.endpoint}/api/spaces/hardware", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(response)
        return [JobHardwareInfo(**hardware) for hardware in response.json()]

    def get_zero_gpu_quota(self, *, token: bool | str | None = None) -> ZeroGpuQuota:
        """Get the ZeroGPU quota of the authenticated user.

        Useful to track ZeroGPU usage when calling ZeroGPU Spaces programmatically (e.g. from an app, an agent or
        an MCP server). See https://huggingface.co/docs/hub/spaces-zerogpu for more details.

        Args:
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                A fine-grained token must have the "Billing > Read billing usage and payment method status"
                permission and an OAuth token must have the `read-billing` scope.

        Returns:
            [`ZeroGpuQuota`]: The ZeroGPU quota of the authenticated user.

        Example:
            ```py
            >>> from huggingface_hub import get_zero_gpu_quota
            >>> quota = get_zero_gpu_quota()
            >>> quota
            ZeroGpuQuota(base=2400, remaining=1810, resets_at=datetime.datetime(2026, 9, 30, 9, 12, 3, tzinfo=datetime.timezone.utc), overquota_used=0)
            >>> print(f"{quota.remaining / 60:.1f} minutes left")
            30.2 minutes left
            ```
        """
        r = get_session().get(
            f"{self.endpoint}/api/spaces/zero-gpu/quota", headers=self._build_hf_headers(token=token)
        )
        if r.status_code == 401:
            # Handled before `hf_raise_for_status` which would treat it as a missing 'zero-gpu/quota' Space repo.
            raise HfHubHTTPError(
                "401 Unauthorized: a valid token is required to get the ZeroGPU quota. Log in with `hf auth login` or"
                " pass a token. See https://huggingface.co/settings/tokens.",
                response=r,
            )
        hf_raise_for_status(r)
        return ZeroGpuQuota(r.json())

    @validate_hf_hub_args
    def request_space_hardware(
        self,
        repo_id: str,
        hardware: SpaceHardware,
        *,
        token: bool | str | None = None,
        sleep_time: int | None = None,
    ) -> SpaceRuntime:
        """Request new hardware for a Space.

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            hardware (`str` or [`SpaceHardware`]):
                Hardware on which to run the Space. Example: `"t4-medium"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            sleep_time (`int`, *optional*):
                Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want
                your Space to sleep (default behavior for upgraded hardware). For free hardware, you can't configure
                the sleep time (value is fixed to 48 hours of inactivity).
                See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.
        Returns:
            [`SpaceRuntime`]: Runtime information about a Space including Space stage and hardware.

        > [!TIP]
        > It is also possible to request hardware directly when creating the Space repo! See [`create_repo`] for details.
        """
        if sleep_time is not None and hardware == SpaceHardware.CPU_BASIC:
            warnings.warn(
                "If your Space runs on the default 'cpu-basic' hardware, it will go to sleep if inactive for more"
                " than 48 hours. This value is not configurable. If you don't want your Space to deactivate or if"
                " you want to set a custom sleep time, you need to upgrade to a paid Hardware.",
                UserWarning,
            )
        payload: dict[str, Any] = {"flavor": hardware}
        if sleep_time is not None:
            payload["sleepTimeSeconds"] = sleep_time
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/hardware",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    @validate_hf_hub_args
    def set_space_sleep_time(self, repo_id: str, sleep_time: int, *, token: bool | str | None = None) -> SpaceRuntime:
        """Set a custom sleep time for a Space running on upgraded hardware..

        Your Space will go to sleep after X seconds of inactivity. You are not billed when your Space is in "sleep"
        mode. If a new visitor lands on your Space, it will "wake it up". Only upgraded hardware can have a
        configurable sleep time. To know more about the sleep stage, please refer to
        https://huggingface.co/docs/hub/spaces-gpus#sleep-time.

        Args:
            repo_id (`str`):
                ID of the repo to update. Example: `"bigcode/in-the-stack"`.
            sleep_time (`int`, *optional*):
                Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want
                your Space to pause (default behavior for upgraded hardware). For free hardware, you can't configure
                the sleep time (value is fixed to 48 hours of inactivity).
                See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        Returns:
            [`SpaceRuntime`]: Runtime information about a Space including Space stage and hardware.

        > [!TIP]
        > It is also possible to set a custom sleep time when requesting hardware with [`request_space_hardware`].
        """
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/sleeptime",
            headers=self._build_hf_headers(token=token),
            json={"seconds": sleep_time},
        )
        hf_raise_for_status(r)
        runtime = SpaceRuntime(r.json())

        hardware = runtime.requested_hardware or runtime.hardware
        if hardware == SpaceHardware.CPU_BASIC:
            warnings.warn(
                "If your Space runs on the default 'cpu-basic' hardware, it will go to sleep if inactive for more"
                " than 48 hours. This value is not configurable. If you don't want your Space to deactivate or if"
                " you want to set a custom sleep time, you need to upgrade to a paid Hardware.",
                UserWarning,
            )
        return runtime

    @validate_hf_hub_args
    def pause_space(self, repo_id: str, *, token: bool | str | None = None) -> SpaceRuntime:
        """Pause your Space.

        A paused Space stops executing until manually restarted by its owner. This is different from the sleeping
        state in which free Spaces go after 48h of inactivity. Paused time is not billed to your account, no matter the
        hardware you've selected. To restart your Space, use [`restart_space`] and go to your Space settings page.

        For more details, please visit [the docs](https://huggingface.co/docs/hub/spaces-gpus#pause).

        Args:
            repo_id (`str`):
                ID of the Space to pause. Example: `"Salesforce/BLIP2"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`SpaceRuntime`]: Runtime information about your Space including `stage=PAUSED` and requested hardware.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
                are not authenticated.
            [`~utils.HfHubHTTPError`]:
                403 Forbidden: only the owner of a Space can pause it. If you want to manage a Space that you don't
                own, either ask the owner by opening a Discussion or duplicate the Space.
            [`~utils.BadRequestError`]:
                If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
                a static Space, you can set it to private.
        """
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/pause", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    @validate_hf_hub_args
    def enable_space_dev_mode(self, repo_id: str, *, token: bool | str | None = None) -> SpaceRuntime:
        """Enable dev mode on a Space.

        Spaces Dev Mode eases the debugging of your application and makes iterating on Spaces faster by allowing you
        to restart your application without stopping the Space container itself. This feature is available as part of
        a PRO or Team & Enterprise plan. See https://huggingface.co/docs/hub/spaces-dev-mode for more details.

        Args:
            repo_id (`str`):
                ID of the Space to enable dev mode. Example: `"Salesforce/BLIP2"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`SpaceRuntime`]: Runtime information about your Space.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
                are not authenticated.
            [`~utils.HfHubHTTPError`]:
                403 Forbidden: only the owner of a Space can set dev mode. If you want to handle a Space that you don't
                own, either ask the owner by opening a Discussion or duplicate the Space.
            [`~utils.BadRequestError`]:
                If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
                a static Space, you can set it to private.
        """
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/dev-mode",
            headers=self._build_hf_headers(token=token),
            json={"enabled": True},
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    @validate_hf_hub_args
    def disable_space_dev_mode(
        self,
        repo_id: str,
        *,
        token: bool | str | None = None,
    ) -> SpaceRuntime:
        """Disable dev mode on a Space.

        Spaces Dev Mode eases the debugging of your application and makes iterating on Spaces faster by allowing you
        to restart your application without stopping the Space container itself. Enabling dev mode requires a PRO or
        Team & Enterprise plan, but disabling it is always allowed (e.g. after a subscription has expired). See
        https://huggingface.co/docs/hub/spaces-dev-mode for more details.

        Args:
            repo_id (`str`):
                ID of the Space to disable dev mode. Example: `"Salesforce/BLIP2"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`SpaceRuntime`]: Runtime information about your Space.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
                are not authenticated.
            [`~utils.HfHubHTTPError`]:
                403 Forbidden: only the owner of a Space can set dev mode. If you want to handle a Space that you don't
                own, either ask the owner by opening a Discussion or duplicate the Space.
            [`~utils.BadRequestError`]:
                If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
                a static Space, you can set it to private.
        """
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/dev-mode",
            headers=self._build_hf_headers(token=token),
            json={"enabled": False},
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    @validate_hf_hub_args
    def restart_space(
        self, repo_id: str, *, token: bool | str | None = None, factory_reboot: bool = False
    ) -> SpaceRuntime:
        """Restart your Space.

        This is the only way to programmatically restart a Space if you've put it on Pause (see [`pause_space`]). You
        must be the owner of the Space to restart it. If you are using an upgraded hardware, your account will be
        billed as soon as the Space is restarted. You can trigger a restart no matter the current state of a Space.

        For more details, please visit [the docs](https://huggingface.co/docs/hub/spaces-gpus#pause).

        Args:
            repo_id (`str`):
                ID of the Space to restart. Example: `"Salesforce/BLIP2"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            factory_reboot (`bool`, *optional*):
                If `True`, the Space will be rebuilt from scratch without caching any requirements.

        Returns:
            [`SpaceRuntime`]: Runtime information about your Space.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
                are not authenticated.
            [`~utils.HfHubHTTPError`]:
                403 Forbidden: only the owner of a Space can restart it. If you want to restart a Space that you don't
                own, either ask the owner by opening a Discussion or duplicate the Space.
            [`~utils.BadRequestError`]:
                If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
                a static Space, you can set it to private.
        """
        params = {}
        if factory_reboot:
            params["factory"] = "true"
        r = get_session().post(
            f"{self.endpoint}/api/spaces/{repo_id}/restart", headers=self._build_hf_headers(token=token), params=params
        )
        hf_raise_for_status(r)
        return SpaceRuntime(r.json())

    def _stream_sse_events(
        self,
        *,
        url: str,
        log_label: str,
        timeout: int,
        follow: bool,
        token: bool | str | None = None,
        skip_previous_events_on_retry: bool = True,
        tolerated_status_codes: tuple[int, ...] = (),
        tolerated_exception_types: tuple[type[Exception], ...] = (),
        on_iteration_end: Callable[[], bool] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Iterable[dict[str, Any]]:
        # Shared SSE streaming loop with retry/backoff and event-index dedup.
        # Used by Spaces logs and Jobs logs/metrics. Two retry styles:
        #   - on_iteration_end is None: retries are the only backstop (Spaces).
        #   - on_iteration_end is set: it polls authoritative state after every
        #     iteration, including clean stream ends; ReadTimeouts/tolerated errors
        #     fall through to it instead of consuming retries (Jobs).
        nb_tries = 0
        max_retries = 5 if follow else 0
        min_wait_time = 1
        max_wait_time = 10
        sleep_time = 0
        start_event_idx = 0
        last_event: dict[str, Any] | None = None
        # Last event of a `tail` request, whose index in the full log is unknown
        resume_after: dict[str, Any] | None = None
        error_to_retry: Exception | None = None
        while True:
            if error_to_retry is not None:
                logger.warning(f"'{error_to_retry}' thrown while requesting {log_label}")
                logger.warning(f"Retrying in {sleep_time}s [Retry {nb_tries}/{max_retries}].")
                error_to_retry = None
                time.sleep(sleep_time)
            try:
                with get_session().stream(
                    "GET",
                    url,
                    headers=self._build_hf_headers(token=token),
                    timeout=timeout,
                    params=params,
                ) as response:
                    if response.status_code == 200:
                        # no-follow: stop at the first event logged after the server's Date (1s resolution)
                        replay_end = None
                        if not follow and (date := response.headers.get("date")):
                            replay_end = parsedate_to_datetime(date) + timedelta(seconds=1)
                        event_idx = -1
                        for line in response.iter_lines():
                            if line and line.startswith("data: {"):
                                event_idx += 1
                                if resume_after is not None:
                                    event = json.loads(line[len("data: ") :])
                                    if event == resume_after:
                                        resume_after, start_event_idx = None, event_idx + 1
                                        continue
                                    if parse_datetime(event["timestamp"]) <= parse_datetime(resume_after["timestamp"]):
                                        continue
                                    # The last `tail` event is missing from the replay: resume at the first later one
                                    resume_after, start_event_idx = None, event_idx
                                if event_idx >= start_event_idx:
                                    if skip_previous_events_on_retry:
                                        start_event_idx += 1
                                    event = json.loads(line[len("data: ") :])
                                    if (
                                        replay_end
                                        and (ts := event.get("timestamp"))
                                        and parse_datetime(ts) > replay_end
                                    ):
                                        break
                                    # New data: retries only count consecutive failures
                                    nb_tries = sleep_time = 0
                                    last_event = event
                                    yield event
                        # Jobs: the stream can end before the Job does, so the stage check below decides
                        if on_iteration_end is None:
                            break
                    elif response.status_code not in tolerated_status_codes:
                        hf_raise_for_status(response)
            except HfHubHTTPError:
                # Permanent HTTP error (404/403/...). Never retry — fail fast.
                raise
            except httpx2.DecodingError:
                # Response ended prematurely.
                break
            except (httpx2.HTTPError, httpcore2.TimeoutException) as err:
                is_no_new_line_timeout = isinstance(err, (httpx2.ReadTimeout, httpcore2.ReadTimeout))
                if is_no_new_line_timeout and not follow:
                    break  # no-follow: timeout means the buffer is drained
                if on_iteration_end is not None:
                    # Authoritative-state mode: ReadTimeouts and tolerated errors
                    # fall through to the post-iteration check without consuming
                    # retries. Note: ReadTimeout is handled here regardless of
                    # `tolerated_exception_types` — entries in that tuple only
                    # fire for non-timeout errors.
                    if is_no_new_line_timeout or type(err) in tolerated_exception_types:
                        pass
                    elif nb_tries >= max_retries:
                        raise
                    else:
                        nb_tries += 1
                        sleep_time = min(max_wait_time, max(min_wait_time, sleep_time * 2))
                        error_to_retry = err
                else:
                    # Retry-only mode: every error in follow mode burns a retry.
                    if nb_tries >= max_retries:
                        if is_no_new_line_timeout:
                            break  # follow mode, silent stream, retries exhausted: give up
                        raise
                    nb_tries += 1
                    sleep_time = min(max_wait_time, max(min_wait_time, sleep_time * 2))
                    error_to_retry = err
            # Drop params after the first attempt: the full replay resumes after the last `tail` event
            if params is not None:
                resume_after = last_event
            params = None
            # no-follow: a single attempt, never loop back
            if not follow:
                break
            if on_iteration_end is not None:
                if on_iteration_end():
                    break
                if error_to_retry is None:
                    # Stream ended or went silent: back off, the Job's stage lags ~1.3s behind its last log line
                    sleep_time = min(max_wait_time, max(2 * min_wait_time, sleep_time * 2))
                    time.sleep(sleep_time)
                    if on_iteration_end():
                        break

    def _fetch_space_logs_sse(
        self,
        *,
        repo_id: str,
        build: bool,
        timeout: int,
        follow: bool,
        token: bool | str | None = None,
    ) -> Iterable[dict[str, Any]]:
        log_type = "build" if build else "run"
        yield from self._stream_sse_events(
            url=f"{self.endpoint}/api/spaces/{repo_id}/logs/{log_type}",
            log_label=f"spaces /logs/{log_type} for repo_id={repo_id!r}",
            timeout=timeout,
            follow=follow,
            token=token,
        )

    @validate_hf_hub_args
    def fetch_space_logs(
        self,
        repo_id: str,
        *,
        build: bool = False,
        follow: bool = False,
        token: bool | str | None = None,
    ) -> Iterable[str]:
        """Fetch the run or build logs of a Space on the Hub.

        Useful for debugging a Space that is failing to build or crashing at runtime,
        especially from a script or agentic workflow where reading logs in a browser
        is not an option.

        Args:
            repo_id (`str`):
                ID of the Space. Example: `"bigcode/in-the-stack"`.
            build (`bool`, *optional*, defaults to `False`):
                If `True`, fetch the container build logs (useful when a Space is stuck
                in `BUILD_ERROR`). If `False` (default), fetch the run logs, i.e. the
                stdout/stderr of the running application.
            follow (`bool`, *optional*, defaults to `False`):
                If `True`, stream logs in real-time (blocking) until the server closes
                the stream or `KeyboardInterrupt` is raised. If `False` (default), fetch
                only the currently buffered logs and return immediately (non-blocking,
                like `docker logs`).
            token (`bool` or `str`, *optional*):
                A valid user access token. Defaults to the locally saved token, which is
                the recommended authentication method. Set to `False` to disable
                authentication. See
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            `Iterable[str]`: A generator yielding log lines as they become available.

        Example:

            ```python
            >>> from huggingface_hub import fetch_space_logs
            >>> # Non-blocking: print currently available run logs and exit.
            >>> for line in fetch_space_logs("username/my-space"):
            ...     print(line, end="")

            >>> # Debug a build failure:
            >>> for line in fetch_space_logs("username/my-space", build=True):
            ...     print(line, end="")

            >>> # Stream run logs until the server closes the stream.
            >>> for line in fetch_space_logs("username/my-space", follow=True):
            ...     print(line, end="")
            ```
        """
        # - Spaces /logs/{run|build} is SSE with `data: {"data": "...", "timestamp": "..."}` events.
        # - Keep-alive messages are sent as empty `data:` events (skipped by the `data: {` filter).
        # - In no-follow mode we use a short read timeout to drain the buffer and return.
        timeout = 120 if follow else 5
        for event in self._fetch_space_logs_sse(
            repo_id=repo_id,
            build=build,
            timeout=timeout,
            follow=follow,
            token=token,
        ):
            yield event["data"]

    @validate_hf_hub_args
    def wait_for_space(
        self,
        repo_id: str,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        token: bool | str | None = None,
    ) -> SpaceRuntime:
        """Wait until a Space reaches a terminal stage (not building/starting).

        Polls [`get_space_runtime`] every `poll_interval` seconds until the Space's stage
        is no longer intermediate (`BUILDING`, `RUNNING_BUILDING`, `APP_STARTING`,
        `RUNNING_APP_STARTING`). Returns the final [`SpaceRuntime`] in all cases — check
        `runtime.stage` to act on the outcome (e.g. `RUNNING` vs `BUILD_ERROR`).
        Transient errors (network errors, 408/429/5xx responses) are retried at the next poll.

        Args:
            repo_id (`str`):
                ID of the Space to wait for. Example: `"username/my-space"`.
            timeout (`float`, *optional*):
                Maximum time to wait in seconds. If `None`, waits indefinitely.
            poll_interval (`float`, *optional*):
                Seconds between status checks. Defaults to 1s.
            token (`bool` or `str`, *optional*):
                A valid user access token. Defaults to the locally saved token, which is the
                recommended authentication method. Set to `False` to disable authentication.
                See https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`SpaceRuntime`]: The final runtime information once the Space reaches a terminal stage.

        Raises:
            `TimeoutError`:
                If the Space has not reached a terminal stage after `timeout` seconds.

        Example:

            ```python
            >>> from huggingface_hub import restart_space, wait_for_space
            >>> restart_space("username/my-space")
            >>> runtime = wait_for_space("username/my-space")
            >>> runtime.stage
            'RUNNING'
            ```
        """
        if timeout is not None and timeout < 0:
            raise ValueError("`timeout` cannot be negative.")
        if poll_interval <= 0:
            raise ValueError("`poll_interval` must be positive.")

        deadline = None if timeout is None else time.monotonic() + timeout
        stage = None
        while True:
            try:
                runtime = self.get_space_runtime(repo_id, token=token)
                if runtime.stage not in INTERMEDIATE_SPACE_STAGES:
                    return runtime
                stage = runtime.stage
            except Exception as err:
                if not _is_transient_error(err):
                    raise
                logger.warning(f"Transient error while waiting for Space '{repo_id}', retrying: {err}")
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= poll_interval:
                # Don't poll again past the deadline: wait for it, then time out
                time.sleep(max(remaining, 0))
                raise TimeoutError(f"Space '{repo_id}' is still in stage '{stage}' after {timeout} seconds.")
            time.sleep(poll_interval)

    @validate_hf_hub_args
    def duplicate_repo(
        self,
        from_id: str,
        to_id: str | None = None,
        *,
        repo_type: str | None = None,
        private: bool | None = None,
        visibility: RepoVisibility_T | None = None,
        token: bool | str | None = None,
        exist_ok: bool = False,
        resource_group_id: str | None = None,
        space_hardware: SpaceHardware | None = None,
        space_sleep_time: int | None = None,
        space_secrets: list[dict[str, str]] | None = None,
        space_variables: list[dict[str, str]] | None = None,
        space_volumes: list[Volume] | None = None,
    ) -> DuplicatedRepoUrl:
        """Duplicate a repo on the Hub (model, dataset, or Space).

        This performs a server-side copy that preserves full git history and LFS objects
        without requiring a local download/upload round-trip.

        The git history is copied right away, but the LFS/Xet files may still be copied in the background once this
        method returns. In that case, `files_copy_pending` is `True` on the returned value and downloading these files
        from the new repo may fail until the copy is complete.

        Args:
            from_id (`str`):
                ID of the repo to duplicate. Example: `"openai/gdpval"`.
            to_id (`str`, *optional*):
                ID of the new repo. Example: `"myorg/my-gdpval"`. If not provided, the new
                repo will have the same name as the original repo, but in your account.
            repo_type (`str`, *optional*):
                Set to `"dataset"` or `"space"` if duplicating a dataset or Space,
                `None` or `"model"` if duplicating a model. Default is `None`.
            private (`bool`, *optional*):
                Whether the new repo should be private or not. Defaults to the same
                privacy as the original repo. Cannot be passed together with `visibility`.
            visibility (`Literal["public", "private", "protected"]`, *optional*):
                Visibility of the new repo. Can be `"public"` or `"private"`, or `"protected"` for Spaces. Defaults
                to the same visibility as the original repo.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
            exist_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if repo already exists.
            resource_group_id (`str`, *optional*):
                Resource group in which to create the new repo. Resource groups is only available for Enterprise Hub organizations and
                allow to define which members of the organization can access the resource. The ID of a resource group
                can be found in the URL of the resource's page on the Hub (e.g. `"66670e5163145ca562cb1988"`).
                To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.
            space_hardware (`SpaceHardware` or `str`, *optional*):
                Choice of Hardware if repo_type is "space". Example: `"t4-medium"`. See
                [`SpaceHardware`] for a complete list.
            space_sleep_time (`int`, *optional*):
                Number of seconds of inactivity to wait before a Space is put to sleep.
                Set to `-1` if you don't want your Space to sleep (default behavior for
                upgraded hardware). For free hardware, you can't configure the sleep time
                (value is fixed to 48 hours of inactivity). Only applicable if repo_type is "space".
                See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.
            space_secrets (`list[dict[str, str]]`, *optional*):
                A list of secret keys to set in your Space. Each item is in the form
                `{"key": ..., "value": ..., "description": ...}` where description is optional.
                Only applicable if repo_type is "space".
                For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.
            space_variables (`list[dict[str, str]]`, *optional*):
                A list of public environment variables to set in your Space. Each item is in
                the form `{"key": ..., "value": ..., "description": ...}` where description
                is optional. Only applicable if repo_type is "space".
                For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.
            space_volumes (`list[Volume]`, *optional*):
                A list of [`Volume`] objects to mount in the Space at duplication time. Each volume has a `type`
                (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), a `source` (repo or bucket ID), a `mount_path`
                (path inside the container), and optional `revision`, `read_only`, and `path` fields.
                Only applicable if repo_type is "space".

        Returns:
            [`DuplicatedRepoUrl`]: URL to the newly created repo. Value is a subclass of [`RepoUrl`] (and of `str`)
            containing attributes like `endpoint`, `repo_type`, `repo_id` and `files_copy_pending`.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
              If one of `from_id` or `to_id` cannot be found. This may be because it doesn't exist,
              or because it is set to `private` and you do not have access.
            [`HfHubHTTPError`]:
              If the HuggingFace API returned an error

        Example:
        ```python
        >>> from huggingface_hub import duplicate_repo

        # Duplicate a model to your account
        >>> repo_url = duplicate_repo("google/gemma-7b")
        >>> repo_url
        RepoUrl('https://huggingface.co/nateraw/gemma-7b',...)
        >>> repo_url.files_copy_pending
        True

        # Duplicate a dataset with a custom name
        >>> duplicate_repo("openai/gdpval", to_id="myorg/my-gdpval", repo_type="dataset")
        RepoUrl('https://huggingface.co/datasets/myorg/my-gdpval',...)

        # Duplicate a Space with custom hardware
        >>> duplicate_repo("multimodalart/dreambooth-training", repo_type="space", space_hardware="t4-medium")
        RepoUrl('https://huggingface.co/spaces/nateraw/dreambooth-training',...)
        ```
        """
        if repo_type not in constants.REPO_TYPES:
            raise ValueError("Invalid repo type")

        resolved_visibility = _resolve_repo_visibility(private=private, visibility=visibility, repo_type=repo_type)

        # Map repo_type to API path segment
        api_prefix = {
            None: "models",
            constants.REPO_TYPE_MODEL: "models",
            constants.REPO_TYPE_DATASET: "datasets",
            constants.REPO_TYPE_SPACE: "spaces",
        }[repo_type]

        # Resolve the target namespace + name. When 'to_id' is provided we take the name from it,
        # otherwise we reuse the source name. Both may be a URL, an 'hf://' URI, or a bare id, so we
        # try 'parse_hf_uri' first and fall back to a plain split ('<namespace>/<name>', or just
        # '<name>' for 'to_id'). A missing namespace defaults to the caller's account.
        to_namespace: str | None = None
        if to_id is not None:
            try:
                to_namespace, to_repo_name = parse_hf_uri(to_id).id.split("/")
            except HfUriError:
                namespace_and_name = to_id.rsplit("/", 1)
                to_namespace = namespace_and_name[0] if len(namespace_and_name) == 2 else None
                to_repo_name = namespace_and_name[-1]
        else:
            try:
                to_repo_name = parse_hf_uri(from_id).id.split("/")[1]
            except HfUriError:
                to_repo_name = from_id.rsplit("/", 1)[-1]
        if to_namespace is None:
            to_namespace = self.whoami(token)["name"]

        payload: dict[str, Any] = {"repository": f"{to_namespace}/{to_repo_name}"}

        if resolved_visibility is not None:
            payload["visibility"] = resolved_visibility
        if resource_group_id is not None:
            payload["resourceGroupId"] = resource_group_id

        # Space-specific options
        space_args: list[tuple[str, str, Any]] = [
            # input arg, payload key, value
            ("space_hardware", "hardware", space_hardware),
            ("space_sleep_time", "sleepTimeSeconds", space_sleep_time),
            ("space_secrets", "secrets", space_secrets),
            ("space_variables", "variables", space_variables),
            ("space_volumes", "volumes", [v.to_dict() for v in space_volumes] if space_volumes else None),
        ]

        if repo_type == "space":
            for _, key, value in space_args:
                if value is not None:
                    payload[key] = value
            if space_sleep_time is not None and space_hardware == SpaceHardware.CPU_BASIC:
                warnings.warn(
                    "If your Space runs on the default 'cpu-basic' hardware, it will go to sleep if inactive for more"
                    " than 48 hours. This value is not configurable. If you don't want your Space to deactivate or if"
                    " you want to set a custom sleep time, you need to upgrade to a paid Hardware.",
                    UserWarning,
                )
        else:
            if provided_space_args := [arg for arg, _, value in space_args if value is not None]:
                warnings.warn(f"Ignoring provided {', '.join(provided_space_args)} because repo_type is not 'space'.")

        r = get_session().post(
            f"{self.endpoint}/api/{api_prefix}/{from_id}/duplicate",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )

        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if exist_ok and err.response.status_code == 409:
                pass
            else:
                raise

        data = r.json()
        repo_url = DuplicatedRepoUrl(data["url"], endpoint=self.endpoint)
        repo_url.files_copy_pending = data.get("filesCopyPending", False)
        return repo_url

    @validate_hf_hub_args
    def set_space_volumes(
        self,
        repo_id: str,
        volumes: list[Volume],
        *,
        token: bool | str | None = None,
    ) -> None:
        """Set volumes for a Space.

        Sets (or replaces) the list of volumes mounted in the Space. Each volume gives the Space's container access
        to a Hub resource (model, dataset, or storage bucket).

        Args:
            repo_id (`str`):
                ID of the Space to update. Example: `"username/my-space"`.
            volumes (`list[Volume]`):
                List of [`Volume`] objects to mount. Each volume has a `type` (`"bucket"`, `"model"`, `"dataset"`, or
                `"space"`), a `source` (repo or bucket ID), a `mount_path` (path inside the container), and optional
                `revision`, `read_only`, and `path` fields.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`BadRequestError`]:
                If the Space is a static Space (volumes are not supported on static Spaces).

        Example:
            ```python
            >>> from huggingface_hub import HfApi, Volume
            >>> api = HfApi()
            >>> api.set_space_volumes(
            ...     "username/my-space",
            ...     volumes=[
            ...         Volume(type="model", source="username/my-model", mount_path="/models", read_only=True),
            ...         Volume(type="bucket", source="username/my-bucket", mount_path="/data"),
            ...     ],
            ... )
            ```
        """
        payload = {"volumes": [vol.to_dict() for vol in volumes]}
        r = get_session().put(
            f"{self.endpoint}/api/spaces/{repo_id}/volumes",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)

    @validate_hf_hub_args
    def delete_space_volumes(
        self,
        repo_id: str,
        *,
        token: bool | str | None = None,
    ) -> None:
        """Remove all volumes from a Space.

        Args:
            repo_id (`str`):
                ID of the Space to update. Example: `"username/my-space"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`BadRequestError`]:
                If the Space has no volumes attached.

        Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> api.delete_space_volumes("username/my-space")
            ```
        """
        r = get_session().delete(
            f"{self.endpoint}/api/spaces/{repo_id}/volumes",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)

    #######################
    # Inference Endpoints #
    #######################

    def list_inference_endpoints(
        self, namespace: str | None = None, *, token: bool | str | None = None
    ) -> list[InferenceEndpoint]:
        """Lists all inference endpoints for the given namespace.

        Args:
            namespace (`str`, *optional*):
                The namespace to list endpoints for. Defaults to the current user. Set to `"*"` to list all endpoints
                from all namespaces (i.e. personal namespace and all orgs the user belongs to).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            list[`InferenceEndpoint`]: A list of all inference endpoints for the given namespace.

        Example:
        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> api.list_inference_endpoints()
        [InferenceEndpoint(name='my-endpoint', ...), ...]
        ```
        """
        # Special case: list all endpoints for all namespaces the user has access to
        if namespace == "*":
            user = self.whoami(token=token)

            # List personal endpoints first
            endpoints: list[InferenceEndpoint] = self.list_inference_endpoints(
                namespace=self._get_namespace(token=token), token=token
            )

            # Then list endpoints for all orgs the user belongs to and ignore 401 errors (no billing or no access)
            for org in user.get("orgs", []):
                try:
                    endpoints += self.list_inference_endpoints(namespace=org["name"], token=token)
                except HfHubHTTPError as error:
                    if error.response.status_code == 401:  # Either no billing or user don't have access)
                        logger.debug("Cannot list Inference Endpoints for org '%s': %s", org["name"], error)
                    pass

            return endpoints

        # Normal case: list endpoints for a specific namespace
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().get(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

        return [
            InferenceEndpoint.from_raw(endpoint, namespace=namespace, token=token, api=self)
            for endpoint in response.json()["items"]
        ]

    def create_inference_endpoint(
        self,
        name: str,
        *,
        repository: str,
        framework: str,
        accelerator: str,
        instance_size: str,
        instance_type: str,
        region: REPO_REGIONS | str | None = None,
        vendor: str | None = None,
        account_id: str | None = None,
        private_link_account_id: str | None = None,
        private_link_region: str | None = None,
        min_replica: int = 1,
        max_replica: int = 1,
        scaling_metric: InferenceEndpointScalingMetric | None = None,
        scaling_threshold: float | None = None,
        scale_to_zero_timeout: int | None = None,
        revision: str | None = None,
        task: str | None = None,
        custom_image: dict | None = None,
        container_registry_username: str | None = None,
        container_registry_password: str | None = None,
        container_command: list[str] | None = None,
        container_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        secrets: dict[str, str] | None = None,
        type: InferenceEndpointType | str = InferenceEndpointType.AUTHENTICATED,
        domain: str | None = None,
        path: str | None = None,
        cache_http_responses: bool | None = None,
        tags: list[str] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> InferenceEndpoint:
        """Create a new Inference Endpoint.

        Pick the hardware with `accelerator`, `instance_type` and `instance_size`, and optionally a `region`: the
        platform chooses a cloud provider and cloud region that offer it. Use [`list_inference_endpoints_hardware`] to
        list the valid combinations.

        Args:
            name (`str`):
                The unique name for the new Inference Endpoint.
            repository (`str`):
                The name of the model repository associated with the Inference Endpoint (e.g. `"gpt2"`).
            framework (`str`):
                The machine learning framework used for the model (e.g. `"custom"`).
            accelerator (`str`):
                The hardware accelerator to be used for inference (e.g. `"cpu"`).
            instance_size (`str`):
                The size or type of the instance to be used for hosting the model (e.g. `"x4"`).
            instance_type (`str`):
                The cloud instance type where the Inference Endpoint will be deployed (e.g. `"intel-icl"`).
            region (`Literal["us", "eu"]`, *optional*):
                The region to deploy in: `"us"` or `"eu"`. The platform picks a cloud provider and cloud region there
                that offers the instance. Defaults to any region. With `vendor` (deprecated), a cloud region to pin
                the Inference Endpoint to instead (e.g. `"us-east-1"`).
            vendor (`str`, *optional*):
                Deprecated, set `region` alone instead. Pins the Inference Endpoint to this cloud provider (e.g.
                `"aws"`), in the cloud region given by `region`.
            account_id (`str`, *optional*):
                Deprecated and ignored. Use `private_link_account_id` and `private_link_region` to configure
                AWS PrivateLink.
            private_link_account_id (`str`, *optional*):
                The AWS account ID allowed to reach the Inference Endpoint through AWS PrivateLink. Requires
                `private_link_region`.
            private_link_region (`str`, *optional*):
                The AWS region of the PrivateLink entry point (`"us-east-1"` or `"eu-west-1"`), where the VPC
                endpoint of `private_link_account_id` will connect. Independent of where the compute runs.
            min_replica (`int`, *optional*):
                The minimum number of replicas (instances) to keep running for the Inference Endpoint. To enable
                scaling to zero, set this value to 0 and adjust `scale_to_zero_timeout` accordingly. Defaults to 1.
            max_replica (`int`, *optional*):
                The maximum number of replicas (instances) to scale to for the Inference Endpoint. Defaults to 1.
            scaling_metric (`str` or [`InferenceEndpointScalingMetric `], *optional*):
                The metric reference for scaling. Either "pendingRequests" or "hardwareUsage" when provided. Defaults to
                None (meaning: let the HF Endpoints service specify the metric).
            scaling_threshold (`float`, *optional*):
                The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided.
                Defaults to None (meaning: let the HF Endpoints service specify the threshold).
            scale_to_zero_timeout (`int`, *optional*):
                The duration in minutes before an inactive endpoint is scaled to zero, or no scaling to zero if
                set to None and `min_replica` is not 0. Defaults to None.
            revision (`str`, *optional*):
                The specific model revision to deploy on the Inference Endpoint (e.g. `"6c0e6080953db56375760c0471a8c5f2929baf11"`).
            task (`str`, *optional*):
                The task on which to deploy the model (e.g. `"text-classification"`).
            custom_image (`dict`, *optional*):
                The container image to run. Either a dict keyed by image variant (e.g.
                `{"vLLM": {"url": "vllm/vllm-openai:v0.23.0", "port": 8000}}`, also `sGLang`, `tgi`, `tei`,
                `llamacpp`, `hfServe`, ...), which is forwarded as-is, or a flat dict describing a custom
                container (e.g. `{"url": ..., "port": ...}`), which is sent as `{"custom": ...}` (see examples).
                Defaults to the Hugging Face managed image.
            container_registry_username (`str`, *optional*):
                Username used to authenticate with the registry hosting a custom container image.
            container_registry_password (`str`, *optional*):
                Password used to authenticate with the registry hosting a custom container image. Requires
                `container_registry_username`. Omitted from the API payload when not provided.
            container_command (`list[str]`, *optional*):
                Override the container entrypoint command (maps to `model.command` in the API payload). Works with
                both managed engine images (e.g. vLLM, SGLang) and custom images.
            container_args (`list[str]`, *optional*):
                Arguments appended to the container entrypoint (maps to `model.args` in the API payload). Works with
                both managed engine images (e.g. vLLM, SGLang) and custom images.
            env (`dict[str, str]`, *optional*):
                Non-secret environment variables to inject in the container environment.
            secrets (`dict[str, str]`, *optional*):
                Secret values to inject in the container environment.
            type ([`InferenceEndpointType]`, *optional*):
                The type of the Inference Endpoint, which can be `"authenticated"` (default), `"public"` or
                `"private"`.
            domain (`str`, *optional*):
                The custom domain for the Inference Endpoint deployment, if setup the inference endpoint will be available at this domain (e.g. `"my-new-domain.cool-website.woof"`).
            path (`str`, *optional*):
                The custom path to the deployed model, should start with a `/` (e.g. `"/models/google-bert/bert-base-uncased"`).
            cache_http_responses (`bool`, *optional*):
                Whether to cache HTTP responses from the Inference Endpoint. Defaults to `False`.
            tags (`list[str]`, *optional*):
                A list of tags to associate with the Inference Endpoint.
            namespace (`str`, *optional*):
                The namespace where the Inference Endpoint will be created. Defaults to the current user's namespace.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

            Returns:
                [`InferenceEndpoint`]: information about the updated Inference Endpoint.

            Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> endpoint = api.create_inference_endpoint(
            ...     "my-endpoint-name",
            ...     repository="gpt2",
            ...     framework="pytorch",
            ...     task="text-generation",
            ...     accelerator="cpu",
            ...     instance_type="intel-icl",
            ...     instance_size="x2",
            ...     region="eu",
            ...     type="authenticated",
            ... )
            >>> endpoint
            InferenceEndpoint(name='my-endpoint-name', status="pending",...)

            # Run inference on the endpoint
            >>> endpoint.client.text_generation(...)
            "..."
            ```

            ```python
            # Start an Inference Endpoint running Zephyr-7b-beta on TGI
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> endpoint = api.create_inference_endpoint(
            ...     "aws-zephyr-7b-beta-0486",
            ...     repository="HuggingFaceH4/zephyr-7b-beta",
            ...     framework="pytorch",
            ...     task="text-generation",
            ...     accelerator="gpu",
            ...     type="authenticated",
            ...     instance_size="x1",
            ...     instance_type="nvidia-a10g",
            ...     env={
            ...           "MAX_BATCH_PREFILL_TOKENS": "2048",
            ...           "MAX_INPUT_LENGTH": "1024",
            ...           "MAX_TOTAL_TOKENS": "1512",
            ...           "MODEL_ID": "/repository"
            ...         },
            ...     custom_image={
            ...         "healthRoute": "/health",
            ...         "url": "ghcr.io/huggingface/text-generation-inference:1.1.0",
            ...     },
            ...    secrets={"MY_SECRET_KEY": "secret_value"},
            ...    tags=["dev", "text-generation"],
            ... )
            ```

            ```python
            # Start an Inference Endpoint running ProsusAI/finbert while scaling to zero in 15 minutes
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()
            >>> endpoint = api.create_inference_endpoint(
            ...     "finbert-classifier",
            ...     repository="ProsusAI/finbert",
            ...     framework="pytorch",
            ...     task="text-classification",
            ...     min_replica=0,
            ...     scale_to_zero_timeout=15,
            ...     accelerator="cpu",
            ...     type="authenticated",
            ...     instance_size="x2",
            ...     instance_type="intel-icl",
            ... )
            >>> endpoint.wait(timeout=300)
            # Run inference on the endpoint
            >>> endpoint.client.text_classification("The financial outlook is positive.")
            ```

        """
        if type == "protected":
            raise ValueError("`type='protected'` is no longer supported. Use `type='authenticated'` instead.")
        if account_id is not None:
            warnings.warn(
                "`account_id` has been ignored. Use `private_link_account_id` and `private_link_region` to configure"
                " AWS PrivateLink.",
                FutureWarning,
            )
        regions = get_args(REPO_REGIONS)
        if vendor is not None:
            if region is None or region in regions:
                raise ValueError(
                    f"`vendor` pins a cloud region, so `region` must be one like 'us-east-1', got {region!r}. To"
                    f" deploy in {' or '.join(map(repr, regions))}, drop `vendor`."
                )
            warnings.warn(
                "`vendor` is deprecated and will be removed in a future version. Set `region` alone to 'us' or 'eu'"
                " instead: the platform picks a cloud provider and cloud region there that offers the instance.",
                FutureWarning,
            )

        namespace = namespace or self._get_namespace(token=token)

        image: dict[str, Any]
        if custom_image is None:
            if container_registry_password is not None and container_registry_username is None:
                raise ValueError("`container_registry_password` requires `container_registry_username`.")
            if container_registry_username is not None:
                raise ValueError("`custom_image` is required when setting container registry credentials.")
            image = {"huggingface": {}}
        else:
            image = _build_endpoint_image_payload(
                custom_image,
                container_registry_username=container_registry_username,
                container_registry_password=container_registry_password,
            )

        payload: dict = {
            "compute": {
                "accelerator": accelerator,
                "instanceSize": instance_size,
                "instanceType": instance_type,
                "scaling": {
                    "maxReplica": max_replica,
                    "minReplica": min_replica,
                    "scaleToZeroTimeout": scale_to_zero_timeout,
                },
            },
            "model": {
                "framework": framework,
                "repository": repository,
                "revision": revision,
                "image": image,
            },
            "name": name,
            "type": type,
        }
        if vendor is not None:
            payload["provider"] = {"region": region, "vendor": vendor}
        elif region is not None:
            payload["compute"]["geoRegion"] = region
        if private_link_account_id is not None:
            if private_link_region is None:
                raise ValueError(
                    "`private_link_region` is required with `private_link_account_id`: the AWS region of the"
                    " PrivateLink entry point, 'us-east-1' or 'eu-west-1'."
                )
            payload["privateService"] = {"accountId": private_link_account_id, "region": private_link_region}
        if scaling_metric:
            payload["compute"]["scaling"]["measure"] = {scaling_metric: scaling_threshold}  # type: ignore
        model_payload: dict[str, Any] = payload["model"]
        # `model.task` is not nullable server-side, unlike `revision`, so omit it rather than sending null.
        if task is not None:
            model_payload["task"] = task
        if container_command is not None:
            model_payload["command"] = container_command
        if container_args is not None:
            model_payload["args"] = container_args
        if env:
            payload["model"]["env"] = env
        if secrets:
            payload["model"]["secrets"] = secrets
        if domain is not None or path is not None:
            payload["route"] = {}
            if domain is not None:
                payload["route"]["domain"] = domain
            if path is not None:
                payload["route"]["path"] = path
        if cache_http_responses is not None:
            payload["cacheHttpResponses"] = cache_http_responses
        if tags is not None:
            payload["tags"] = tags

        response = get_session().post(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(response)

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    @experimental
    @validate_hf_hub_args
    def create_inference_endpoint_from_catalog(
        self,
        repo_id: str | None = None,
        *,
        recipe_id: str | None = None,
        name: str | None = None,
        accelerator: Literal["cpu", "gpu", "neuron"] | str | None = None,
        gguf_file: str | None = None,
        token: bool | str | None = None,
        namespace: str | None = None,
    ) -> InferenceEndpoint:
        """Create a new Inference Endpoint from the Hugging Face Inference Catalog.

        The goal of the Inference Catalog is to provide a curated list of models that are optimized for inference
        and for which default configurations have been tested. See https://endpoints.huggingface.co/catalog for a list
        of available models in the catalog.

        Each catalog model is deployed through a *recipe*: a hardware and engine combination that has been tested for
        it. Pass `repo_id` to deploy the default recipe of a model, optionally narrowed down with `accelerator` and
        `gguf_file`, or pass `recipe_id` to deploy an exact recipe listed by [`list_inference_catalog`].

        Args:
            repo_id (`str`, *optional*):
                The ID of the model in the catalog to deploy as an Inference Endpoint. Mutually exclusive with
                `recipe_id`.
            recipe_id (`str`, *optional*):
                The ID of the catalog recipe to deploy (see [`InferenceCatalogRecipe`]). Mutually exclusive with
                `repo_id`.
            name (`str`, *optional*):
                The unique name for the new Inference Endpoint. If not provided, a random name will be generated.
            accelerator (`str`, *optional*):
                The hardware accelerator to be used for inference. Possible values include `"cpu"`, `"gpu"`, and
                `"neuron"`. If not provided, the server will use a default appropriate for the model. Only valid
                with `repo_id`.
            gguf_file (`str`, *optional*):
                The GGUF file to deploy, for models that have one recipe per quant (e.g.
                `"Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"`). Only valid with `repo_id`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
            namespace (`str`, *optional*):
                The namespace where the Inference Endpoint will be created. Defaults to the current user's namespace.

        Returns:
            [`InferenceEndpoint`]: information about the new Inference Endpoint.

        > [!WARNING]
        > `create_inference_endpoint_from_catalog` is experimental. Its API is subject to change in the future. Please provide feedback
        > if you have any suggestions or requests.
        """
        if token is False:
            raise ValueError(
                "Cannot use `token=False` with `create_inference_endpoint_from_catalog` as it requires authentication."
            )
        if (repo_id is None) == (recipe_id is None):
            raise ValueError("Provide exactly one of `repo_id` or `recipe_id`.")
        if recipe_id is not None and (accelerator is not None or gguf_file is not None):
            # `accelerator` and `gguf_file` pick a recipe among the ones of a model. A `recipe_id` already is one, so
            # the server would silently ignore them.
            raise ValueError(
                "`accelerator` and `gguf_file` cannot be used with `recipe_id`, which already is a recipe."
            )

        token = token or self.token or get_token()
        namespace = namespace or self._get_namespace(token=token)
        payload: dict = {"namespace": namespace}
        if name is not None:
            payload["config"] = {"name": name}

        if recipe_id is not None:
            url = f"{constants.INFERENCE_CATALOG_ENDPOINT}/recipe/{recipe_id}/deploy"
        else:
            url = f"{constants.INFERENCE_CATALOG_ENDPOINT}/model/{repo_id}/deploy"
            if accelerator is not None:
                payload["accelerator"] = accelerator
            if gguf_file is not None:
                payload["ggufFile"] = gguf_file

        response = get_session().post(url, headers=self._build_hf_headers(token=token), json=payload)
        hf_raise_for_status(response)
        return InferenceEndpoint.from_raw(response.json()["endpoint"], namespace=namespace, token=token, api=self)

    @experimental
    @validate_hf_hub_args
    def list_inference_catalog(
        self,
        *,
        accelerator: Literal["cpu", "gpu", "neuron"] | str | None = None,
        engine: Literal["llamacpp", "sglang", "tei", "vllm"] | str | None = None,
        license: str | None = None,
        task: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        token: bool | str | None = None,
    ) -> list[InferenceCatalogModel]:
        """List models available in the Hugging Face Inference Catalog.

        The goal of the Inference Catalog is to provide a curated list of models that are optimized for inference
        and for which default configurations have been tested. See https://endpoints.huggingface.co/catalog for a list
        of available models in the catalog.

        Use [`create_inference_endpoint_from_catalog`] to deploy a model or a recipe from the catalog.

        Args:
            accelerator (`str`, *optional*):
                Only return models that have a recipe for this accelerator (`"cpu"`, `"gpu"` or `"neuron"`).
            engine (`str`, *optional*):
                Only return models that have a recipe for this inference engine (e.g. `"vllm"`, `"llamacpp"`,
                `"tei"`, `"sglang"`).
            license (`str`, *optional*):
                Only return models under this license (e.g. `"Apache 2.0"`).
            task (`str`, *optional*):
                Only return models for this task (e.g. `"text-generation"`).
            search (`str`, *optional*):
                Only return models matching this search query.
            limit (`int`, *optional*):
                The maximum number of models to return.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

        Returns:
            `list[InferenceCatalogModel]`: The models available in the catalog, each with its tested recipes.

        Example:
        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> catalog = api.list_inference_catalog(task="text-generation", accelerator="neuron")
        >>> [(model.repo_id, [recipe.id for recipe in model.recipes]) for model in catalog]
        [('meta-llama/Llama-3.1-8B-Instruct', ['sizzling-biryani-g4xsi1ac', 'artisanal-quinoa-yz9ynamx']), ...]
        ```

        > [!WARNING]
        > `list_inference_catalog` is experimental. Its API is subject to change in the future. Please provide feedback
        > if you have any suggestions or requests.
        """
        params = {
            "accelerator": accelerator,
            "engine": engine,
            "license": license,
            "task": task,
            "search": search,
            "limit": limit,
        }
        response = get_session().get(
            f"{constants.INFERENCE_CATALOG_ENDPOINT}/list",
            headers=self._build_hf_headers(token=token),
            params={key: value for key, value in params.items() if value is not None},
        )
        hf_raise_for_status(response)
        return [InferenceCatalogModel.from_raw(item) for item in response.json()["items"]]

    def get_inference_endpoint(
        self, name: str, *, namespace: str | None = None, token: bool | str | None = None
    ) -> InferenceEndpoint:
        """Get information about an Inference Endpoint.

        Args:
            name (`str`):
                The name of the Inference Endpoint to retrieve information about.
            namespace (`str`, *optional*):
                The namespace in which the Inference Endpoint is located. Defaults to the current user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`InferenceEndpoint`]: information about the requested Inference Endpoint.

        Example:
        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> endpoint = api.get_inference_endpoint("my-text-to-image")
        >>> endpoint
        InferenceEndpoint(name='my-text-to-image', ...)

        # Get status
        >>> endpoint.status
        'running'
        >>> endpoint.url
        'https://68a0f3b5c6ee5c9dcc0e0a01.endpoints.huggingface.cloud'

        # Run inference
        >>> endpoint.client.text_to_image(...)
        ```
        """
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().get(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    def update_inference_endpoint(
        self,
        name: str,
        *,
        # Compute update
        accelerator: str | None = None,
        instance_size: str | None = None,
        instance_type: str | None = None,
        region: REPO_REGIONS | str | None = None,
        min_replica: int | None = None,
        max_replica: int | None = None,
        scale_to_zero_timeout: int | None = None,
        scaling_metric: InferenceEndpointScalingMetric | None = None,
        scaling_threshold: float | None = None,
        # Model update
        repository: str | None = None,
        framework: str | None = None,
        revision: str | None = None,
        task: str | None = None,
        custom_image: dict | None = None,
        container_command: list[str] | None = None,
        container_args: list[str] | None = None,
        tensor_parallel_size: int | None = None,
        data_parallel_size: int | None = None,
        env: dict[str, str] | None = None,
        secrets: dict[str, str] | None = None,
        # Route update
        domain: str | None = None,
        path: str | None = None,
        # Other
        cache_http_responses: bool | None = None,
        tags: list[str] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> InferenceEndpoint:
        """Update an Inference Endpoint.

        This method allows the update of either the compute configuration, the deployed model, the route, or any combination.
        All arguments are optional but at least one must be provided.

        For convenience, you can also update an Inference Endpoint using [`InferenceEndpoint.update`].

        Args:
            name (`str`):
                The name of the Inference Endpoint to update.

            accelerator (`str`, *optional*):
                The hardware accelerator to be used for inference (e.g. `"cpu"`).
            instance_size (`str`, *optional*):
                The size or type of the instance to be used for hosting the model (e.g. `"x4"`).
            instance_type (`str`, *optional*):
                The cloud instance type where the Inference Endpoint will be deployed (e.g. `"intel-icl"`).
            region (`Literal["us", "eu"]`, *optional*):
                The region to move the Inference Endpoint to: `"us"` or `"eu"`. The platform picks a cloud provider
                and cloud region there that offers the instance.
            min_replica (`int`, *optional*):
                The minimum number of replicas (instances) to keep running for the Inference Endpoint.
            max_replica (`int`, *optional*):
                The maximum number of replicas (instances) to scale to for the Inference Endpoint.
            scale_to_zero_timeout (`int`, *optional*):
                The duration in minutes before an inactive endpoint is scaled to zero.
            scaling_metric (`str` or [`InferenceEndpointScalingMetric `], *optional*):
                The metric reference for scaling. Either "pendingRequests" or "hardwareUsage" when provided.
                Defaults to None.
            scaling_threshold (`float`, *optional*):
                The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided.
                Defaults to None.
            repository (`str`, *optional*):
                The name of the model repository associated with the Inference Endpoint (e.g. `"gpt2"`).
            framework (`str`, *optional*):
                The machine learning framework used for the model (e.g. `"custom"`).
            revision (`str`, *optional*):
                The specific model revision to deploy on the Inference Endpoint (e.g. `"6c0e6080953db56375760c0471a8c5f2929baf11"`).
            task (`str`, *optional*):
                The task on which to deploy the model (e.g. `"text-classification"`).
            custom_image (`dict`, *optional*):
                The container image to run. Either a dict keyed by image variant (e.g.
                `{"vLLM": {"url": "vllm/vllm-openai:v0.23.0", "port": 8000}}`, also `sGLang`, `tgi`, `tei`,
                `llamacpp`, `hfServe`, ...), which is forwarded as-is, or a flat dict describing a custom
                container (e.g. `{"url": ..., "port": ...}`), which is sent as `{"custom": ...}`.
            container_command (`list[str]`, *optional*):
                Override the container entrypoint command (maps to `model.command` in the API payload). Works with
                both managed engine images (e.g. vLLM, SGLang) and custom images.
            container_args (`list[str]`, *optional*):
                Arguments appended to the container entrypoint (maps to `model.args` in the API payload). Works with
                both managed engine images (e.g. vLLM, SGLang) and custom images.
            tensor_parallel_size (`int`, *optional*):
                Number of accelerators to shard a single model copy across (vLLM and SGLang images). Written inside
                the engine image config. The API requires `model.image` as a whole, so when `custom_image` is not
                given the image currently configured on the endpoint is fetched and updated in place.
            data_parallel_size (`int`, *optional*):
                Number of model copies to run, one per accelerator (vLLM images). Same handling as
                `tensor_parallel_size`.
            env (`dict[str, str]`, *optional*):
                Non-secret environment variables to inject in the container environment
            secrets (`dict[str, str]`, *optional*):
                Secret values to inject in the container environment.

            domain (`str`, *optional*):
                The custom domain for the Inference Endpoint deployment, if setup the inference endpoint will be available at this domain (e.g. `"my-new-domain.cool-website.woof"`).
            path (`str`, *optional*):
                The custom path to the deployed model, should start with a `/` (e.g. `"/models/google-bert/bert-base-uncased"`).

            cache_http_responses (`bool`, *optional*):
                Whether to cache HTTP responses from the Inference Endpoint.
            tags (`list[str]`, *optional*):
                A list of tags to associate with the Inference Endpoint.

            namespace (`str`, *optional*):
                The namespace where the Inference Endpoint will be updated. Defaults to the current user's namespace.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`InferenceEndpoint`]: information about the updated Inference Endpoint.
        """
        namespace = namespace or self._get_namespace(token=token)

        # Populate only the fields that are not None
        payload: dict = defaultdict(lambda: defaultdict(dict))
        if accelerator is not None:
            payload["compute"]["accelerator"] = accelerator
        if instance_size is not None:
            payload["compute"]["instanceSize"] = instance_size
        if instance_type is not None:
            payload["compute"]["instanceType"] = instance_type
        if region is not None:
            payload["compute"]["geoRegion"] = region
        if max_replica is not None:
            payload["compute"]["scaling"]["maxReplica"] = max_replica
        if min_replica is not None:
            payload["compute"]["scaling"]["minReplica"] = min_replica
        if scale_to_zero_timeout is not None:
            payload["compute"]["scaling"]["scaleToZeroTimeout"] = scale_to_zero_timeout
        if scaling_metric:
            payload["compute"]["scaling"]["measure"] = {scaling_metric: scaling_threshold}
        if repository is not None:
            payload["model"]["repository"] = repository
        if framework is not None:
            payload["model"]["framework"] = framework
        if revision is not None:
            payload["model"]["revision"] = revision
        if task is not None:
            payload["model"]["task"] = task
        if custom_image is not None:
            payload["model"]["image"] = _build_endpoint_image_payload(custom_image)
        if tensor_parallel_size is not None or data_parallel_size is not None:
            # The parallelism sizes cannot be sent on their own: `model.image` is a union and `url` is required
            # inside the variant. Start from the caller's image, or from the one the endpoint currently runs.
            image = payload["model"].get("image")
            if not image:
                current = self.get_inference_endpoint(name, namespace=namespace, token=token)
                # `model.image` is required server-side, so an endpoint always has one. If it somehow doesn't,
                # `_set_parallelism_in_image` rejects the empty payload below.
                image = (current.raw.get("model") or {}).get("image") or {}
                if "credentials" in next(iter(image.values()), {}):
                    # The API does not return registry credentials in full, so echoing the fetched image back
                    # would overwrite them with the redacted values.
                    raise ValueError(
                        f"Endpoint '{name}' runs an image with registry credentials, which cannot be safely"
                        " round-tripped. Pass the full image explicitly to set the parallelism sizes."
                    )
            payload["model"]["image"] = _set_parallelism_in_image(
                image, tensor_parallel_size=tensor_parallel_size, data_parallel_size=data_parallel_size
            )
        if container_command is not None:
            payload["model"]["command"] = container_command
        if container_args is not None:
            payload["model"]["args"] = container_args
        if env is not None:
            payload["model"]["env"] = env
        if secrets is not None:
            payload["model"]["secrets"] = secrets
        if domain is not None:
            payload["route"]["domain"] = domain
        if path is not None:
            payload["route"]["path"] = path
        if cache_http_responses is not None:
            payload["cacheHttpResponses"] = cache_http_responses
        if tags is not None:
            payload["tags"] = tags

        response = get_session().put(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(response)

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    def delete_inference_endpoint(
        self, name: str, *, namespace: str | None = None, token: bool | str | None = None
    ) -> None:
        """Delete an Inference Endpoint.

        This operation is not reversible. If you don't want to be charged for an Inference Endpoint, it is preferable
        to pause it with [`pause_inference_endpoint`] or scale it to zero with [`scale_to_zero_inference_endpoint`].

        For convenience, you can also delete an Inference Endpoint using [`InferenceEndpoint.delete`].

        Args:
            name (`str`):
                The name of the Inference Endpoint to delete.
            namespace (`str`, *optional*):
                The namespace in which the Inference Endpoint is located. Defaults to the current user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        namespace = namespace or self._get_namespace(token=token)
        response = get_session().delete(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    def pause_inference_endpoint(
        self, name: str, *, namespace: str | None = None, token: bool | str | None = None
    ) -> InferenceEndpoint:
        """Pause an Inference Endpoint.

        A paused Inference Endpoint will not be charged. It can be resumed at any time using [`resume_inference_endpoint`].
        This is different than scaling the Inference Endpoint to zero with [`scale_to_zero_inference_endpoint`], which
        would be automatically restarted when a request is made to it.

        For convenience, you can also pause an Inference Endpoint using [`pause_inference_endpoint`].

        Args:
            name (`str`):
                The name of the Inference Endpoint to pause.
            namespace (`str`, *optional*):
                The namespace in which the Inference Endpoint is located. Defaults to the current user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`InferenceEndpoint`]: information about the paused Inference Endpoint.
        """
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().post(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}/pause",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    def resume_inference_endpoint(
        self,
        name: str,
        *,
        namespace: str | None = None,
        running_ok: bool = True,
        token: bool | str | None = None,
    ) -> InferenceEndpoint:
        """Resume an Inference Endpoint.

        For convenience, you can also resume an Inference Endpoint using [`InferenceEndpoint.resume`].

        Args:
            name (`str`):
                The name of the Inference Endpoint to resume.
            namespace (`str`, *optional*):
                The namespace in which the Inference Endpoint is located. Defaults to the current user.
            running_ok (`bool`, *optional*):
                If `True`, the method will not raise an error if the Inference Endpoint is already running. Defaults to
                `True`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`InferenceEndpoint`]: information about the resumed Inference Endpoint.
        """
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().post(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}/resume",
            headers=self._build_hf_headers(token=token),
        )
        try:
            hf_raise_for_status(response)
        except HfHubHTTPError as error:
            # If already running (and it's ok), then fetch current status and return
            if running_ok and error.response.status_code == 400 and "already running" in error.response.text:
                return self.get_inference_endpoint(name, namespace=namespace, token=token)
            # Otherwise, raise the error
            raise

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    def scale_to_zero_inference_endpoint(
        self, name: str, *, namespace: str | None = None, token: bool | str | None = None
    ) -> InferenceEndpoint:
        """Scale Inference Endpoint to zero.

        An Inference Endpoint scaled to zero will not be charged. It will be resume on the next request to it, with a
        cold start delay. This is different than pausing the Inference Endpoint with [`pause_inference_endpoint`], which
        would require a manual resume with [`resume_inference_endpoint`].

        For convenience, you can also scale an Inference Endpoint to zero using [`InferenceEndpoint.scale_to_zero`].

        Args:
            name (`str`):
                The name of the Inference Endpoint to scale to zero.
            namespace (`str`, *optional*):
                The namespace in which the Inference Endpoint is located. Defaults to the current user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`InferenceEndpoint`]: information about the scaled-to-zero Inference Endpoint.
        """
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().post(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/endpoint/{namespace}/{name}/scale-to-zero",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

        return InferenceEndpoint.from_raw(response.json(), namespace=namespace, token=token, api=self)

    def list_inference_endpoints_hardware(
        self, *, namespace: str | None = None, token: bool | str | None = None
    ) -> list[InferenceEndpointHardware]:
        """List the hardware available to deploy an Inference Endpoint on.

        Each entry is an instance type and size, with the exact `accelerator`, `instance_type` and `instance_size`
        values expected by [`create_inference_endpoint`], its availability in each region (`region`),
        its price and the accelerator quota of the namespace.

        Args:
            namespace (`str`, *optional*):
                The namespace whose available hardware and accelerator quota to list. Defaults to the current user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

        Returns:
            `list[InferenceEndpointHardware]`: The hardware available in any region, including the
            hardware that is currently unavailable or deprecated.

        Example:
        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> hardware = api.list_inference_endpoints_hardware()
        >>> [hw.id for hw in hardware if hw.accelerator == "gpu" and hw.regions.get("eu") == "available"]
        ['nvidia-l4-x1', 'nvidia-l4-x4', ...]
        ```
        """
        namespace = namespace or self._get_namespace(token=token)

        response = get_session().get(
            f"{constants.INFERENCE_ENDPOINTS_ENDPOINT}/compute/{namespace}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

        return [InferenceEndpointHardware.from_raw(compute) for compute in response.json()["computes"]]

    def _get_namespace(self, token: bool | str | None = None) -> str:
        """Get the default namespace for the current user."""
        me = self.whoami(token=token)
        if me["type"] == "user":
            return me["name"]
        else:
            raise ValueError(
                "Cannot determine default namespace. You must provide a 'namespace' as input or be logged in as a"
                " user."
            )

    #####################
    # Billing Endpoints #
    #####################

    def _billing_request(
        self, method: str, path: str, *, namespace: str | None, token: bool | str | None, **kwargs: Any
    ) -> httpx2.Response:
        """Call a billing route of the authenticated user (`/settings`) or of an organization (`/organizations`).

        The server has no route that accepts both. When `namespace` is set, the organization route is tried first
        (most common case). It answers a plain 404 for anything that is not an organization (a username or a missing
        org). Only in that case, and only if `namespace` is the authenticated user, the request is retried on the
        user route. Any other error, or a 404 for a namespace that cannot be confirmed as the user's own, is raised
        as-is.
        """
        headers = self._build_hf_headers(token=token)
        user_url = f"{self.endpoint}/api/settings/billing/{path}"
        if namespace is None:
            r = get_session().request(method, user_url, headers=headers, **kwargs)
            hf_raise_for_status(r)
            return r

        r = get_session().request(
            method, f"{self.endpoint}/api/organizations/{namespace}/billing/{path}", headers=headers, **kwargs
        )
        try:
            hf_raise_for_status(r)
            return r
        except HfHubHTTPError as org_error:
            if r.status_code != 404:
                raise
            try:
                is_own_namespace = namespace == self.whoami(token=token, cache=True)["name"]
            except Exception as whoami_error:
                raise org_error from whoami_error
            if not is_own_namespace:
                raise

        r = get_session().request(method, user_url, headers=headers, **kwargs)
        hf_raise_for_status(r)
        return r

    def get_credits(self, *, namespace: str | None = None, token: bool | str | None = None) -> CreditsInfo:
        """Get the credits balance of a user or an organization.

        Credits are used across Hugging Face products (Jobs, Inference Providers, Spaces, ...).

        Args:
            namespace (`str`, *optional*):
                The user or organization to get the credits of. Defaults to the authenticated user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                A fine-grained token must have the "Billing > Read billing usage and payment method status"
                permission and an OAuth token must have the `read-billing` scope.

        Returns:
            [`CreditsInfo`]: The total balance, the billing mode and the detail of each credit balance.

        Example:
            ```py
            >>> from huggingface_hub import get_credits
            >>> credits = get_credits()
            >>> credits.balance_usd
            12.5
            >>> credits = get_credits(namespace="my-org")
            ```
        """
        r = self._billing_request("GET", "credits", namespace=namespace, token=token)
        return CreditsInfo(**r.json())

    def create_credits_purchase_link(
        self, amount_usd: int, *, namespace: str | None = None, token: bool | str | None = None
    ) -> CreditsPurchaseLink:
        """Create a link to purchase prepaid credits for a user or an organization.

        Nothing is charged: the purchase must be confirmed by opening the link in a browser. The same link is also
        sent by email to the token owner. Useful for agents that need a human to add credits before continuing.

        Args:
            amount_usd (`int`):
                The amount of credits to purchase, in USD. Allowed values are checked by the server.
            namespace (`str`, *optional*):
                The user or organization to purchase credits for. Defaults to the authenticated user.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                A fine-grained token or an OAuth token must have the billing write permission.

        Returns:
            [`CreditsPurchaseLink`]: The link to open to confirm the purchase.

        Example:
            ```py
            >>> from huggingface_hub import create_credits_purchase_link
            >>> link = create_credits_purchase_link(50)
            >>> print(f"Open {link.url} to confirm the purchase.")
            ```
        """
        r = self._billing_request(
            "POST", "prepaid-credits/purchase-link", namespace=namespace, token=token, json={"amountUsd": amount_usd}
        )
        return CreditsPurchaseLink(**r.json())

    ########################
    # Collection Endpoints #
    ########################
    @validate_hf_hub_args
    def list_collections(
        self,
        *,
        owner: list[str] | str | None = None,
        item: list[str] | str | None = None,
        sort: CollectionSort_T | None = None,
        limit: int | None = None,
        token: bool | str | None = None,
    ) -> Iterable[Collection]:
        """List collections on the Huggingface Hub, given some filters.

        > [!WARNING]
        > When listing collections, the item list per collection is truncated to 4 items maximum. To retrieve all items
        > from a collection, you must use [`get_collection`].

        Args:
            owner (`list[str]` or `str`, *optional*):
                Filter by owner's username.
            item (`list[str]` or `str`, *optional*):
                Filter collections containing a particular items. Example: `"models/teknium/OpenHermes-2.5-Mistral-7B"`, `"datasets/squad"` or `"papers/2311.12983"`.
            sort (`Literal["lastModified", "trending", "upvotes"]`, *optional*):
                Sort collections by last modified, trending or upvotes.
            limit (`int`, *optional*):
                Maximum number of collections to be returned.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[Collection]`: an iterable of [`Collection`] objects.
        """
        # Construct the API endpoint
        path = f"{self.endpoint}/api/collections"
        headers = self._build_hf_headers(token=token)
        params: dict = {}
        if owner is not None:
            params.update({"owner": owner})
        if item is not None:
            params.update({"item": item})
        if sort is not None:
            params.update({"sort": sort})
        if limit is not None:
            params.update({"limit": limit})

        # Paginate over the results until limit is reached
        items = paginate(path, headers=headers, params=params)
        if limit is not None:
            items = islice(items, limit)  # Do not iterate over all pages

        # Parse as Collection and return
        for position, collection_data in enumerate(items):
            yield Collection(position=position, **collection_data)

    def get_collection(self, collection_slug: str, *, token: bool | str | None = None) -> Collection:
        """Gets information about a Collection on the Hub.

        Args:
            collection_slug (`str`):
                Slug of the collection of the Hub. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns: [`Collection`]

        Example:

        ```py
        >>> from huggingface_hub import get_collection
        >>> collection = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")
        >>> collection.title
        'Recent models'
        >>> len(collection.items)
        37
        >>> collection.items[0]
        CollectionItem(
            item_object_id='651446103cd773a050bf64c2',
            item_id='TheBloke/U-Amethyst-20B-AWQ',
            item_type='model',
            position=88,
            note=None
        )
        ```
        """
        r = get_session().get(
            f"{self.endpoint}/api/collections/{collection_slug}", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(r)
        return Collection(**{**r.json(), "endpoint": self.endpoint})

    def create_collection(
        self,
        title: str,
        *,
        namespace: str | None = None,
        description: str | None = None,
        private: bool = False,
        resource_group_id: str | None = None,
        exists_ok: bool = False,
        token: bool | str | None = None,
    ) -> Collection:
        """Create a new Collection on the Hub.

        Args:
            title (`str`):
                Title of the collection to create. Example: `"Recent models"`.
            namespace (`str`, *optional*):
                Namespace of the collection to create (username or org). Will default to the owner name.
            description (`str`, *optional*):
                Description of the collection to create. The maximum size for a description is 150 characters.
            private (`bool`, *optional*):
                Whether the collection should be private or not. Defaults to `False` (i.e. public collection).
            resource_group_id (`str`, *optional*):
                Assign the collection to a resource group of the owning organization. Only valid for
                organization-owned collections. The resource group ID is a 24-character hexadecimal string.
            exists_ok (`bool`, *optional*):
                If `True`, do not raise an error if collection already exists.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns: [`Collection`]

        Example:

        ```py
        >>> from huggingface_hub import create_collection
        >>> collection = create_collection(
        ...     title="ICCV 2023",
        ...     description="Portfolio of models, papers and demos I presented at ICCV 2023",
        ... )
        >>> collection.slug
        "username/iccv-2023-64f9a55bb3115b4f513ec026"
        ```
        """
        if namespace is None:
            namespace = self.whoami(token)["name"]

        payload = {
            "title": title,
            "namespace": namespace,
            "private": private,
        }
        if description is not None:
            payload["description"] = description
        if resource_group_id is not None:
            payload["resourceGroupId"] = resource_group_id

        r = get_session().post(
            f"{self.endpoint}/api/collections", headers=self._build_hf_headers(token=token), json=payload
        )
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if exists_ok and err.response.status_code == 409:
                # Collection already exists and `exists_ok=True`
                slug = r.json()["slug"]
                return self.get_collection(slug, token=token)
            else:
                raise
        return Collection(**{**r.json(), "endpoint": self.endpoint})

    def update_collection_metadata(
        self,
        collection_slug: str,
        *,
        title: str | None = None,
        description: str | None = None,
        position: int | None = None,
        private: bool | None = None,
        theme: str | None = None,
        token: bool | str | None = None,
    ) -> Collection:
        """Update metadata of a collection on the Hub.

        All arguments are optional. Only provided metadata will be updated.

        Args:
            collection_slug (`str`):
                Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            title (`str`):
                Title of the collection to update.
            description (`str`, *optional*):
                Description of the collection to update. The maximum size for a description is 150 characters.
            position (`int`, *optional*):
                New position of the collection in the list of collections of the user.
            private (`bool`, *optional*):
                Whether the collection should be private or not.
            theme (`str`, *optional*):
                Theme of the collection on the Hub.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns: [`Collection`]

        Example:

        ```py
        >>> from huggingface_hub import update_collection_metadata
        >>> collection = update_collection_metadata(
        ...     collection_slug="username/iccv-2023-64f9a55bb3115b4f513ec026",
        ...     title="ICCV Oct. 2023",
        ...     description="Portfolio of models, datasets, papers and demos I presented at ICCV Oct. 2023",
        ...     private=False,
        ...     theme="pink",
        ... )
        >>> collection.slug
        "username/iccv-oct-2023-64f9a55bb3115b4f513ec026"
        # ^collection slug got updated but not the trailing ID
        ```
        """
        payload = {
            "position": position,
            "private": private,
            "theme": theme,
            "title": title,
            "description": description,
        }
        r = get_session().patch(
            f"{self.endpoint}/api/collections/{collection_slug}",
            headers=self._build_hf_headers(token=token),
            # Only send not-none values to the API
            json={key: value for key, value in payload.items() if value is not None},
        )
        hf_raise_for_status(r)
        return Collection(**{**r.json()["data"], "endpoint": self.endpoint})

    def update_collection_resource_group(
        self,
        collection_slug: str,
        resource_group_id: str | None,
        *,
        token: bool | str | None = None,
    ) -> None:
        """Assign a collection to a resource group, or remove it from any resource group.

        Only valid for organization-owned collections.

        Args:
            collection_slug (`str`):
                Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            resource_group_id (`str` or `None`):
                The resource group to assign the collection to, as a 24-character hexadecimal string. If `None`,
                the collection is removed from any resource group.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import update_collection_resource_group
        >>> update_collection_resource_group(
        ...     collection_slug="my-org/iccv-2023-64f9a55bb3115b4f513ec026",
        ...     resource_group_id="66980ecfc1e12a49c8f0e42d",
        ... )
        ```
        """
        r = get_session().post(
            f"{self.endpoint}/api/collections/{collection_slug}/resource-group",
            headers=self._build_hf_headers(token=token),
            json={"resourceGroupId": resource_group_id},
        )
        hf_raise_for_status(r)

    def delete_collection(
        self, collection_slug: str, *, missing_ok: bool = False, token: bool | str | None = None
    ) -> None:
        """Delete a collection on the Hub.

        Args:
            collection_slug (`str`):
                Slug of the collection to delete. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            missing_ok (`bool`, *optional*):
                If `True`, do not raise an error if the collection doesn't exist.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import delete_collection
        >>> collection = delete_collection("username/useless-collection-64f9a55bb3115b4f513ec026", missing_ok=True)
        ```

        > [!WARNING]
        > This is a non-revertible action. A deleted collection cannot be restored.
        """
        r = get_session().delete(
            f"{self.endpoint}/api/collections/{collection_slug}", headers=self._build_hf_headers(token=token)
        )
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if missing_ok and err.response.status_code == 404:
                # Collection doesn't exist and `missing_ok=True`
                return
            else:
                raise

    def add_collection_item(
        self,
        collection_slug: str,
        item_id: str,
        item_type: CollectionItemType_T,
        *,
        note: str | None = None,
        exists_ok: bool = False,
        token: bool | str | None = None,
    ) -> Collection:
        """Add an item to a collection on the Hub.

        Args:
            collection_slug (`str`):
                Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            item_id (`str`):
                Id of the item to add to the collection. Use the repo_id for repos/spaces/datasets,
                the paper id for papers, the slug of another collection (e.g. `"moonshotai/kimi-k2"`)
                or a bucket id (e.g. `"namespace/bucket-name"`).
            item_type (`str`):
                Type of the item to add. Can be one of `"model"`, `"dataset"`, `"space"`, `"paper"`, `"collection"`
                or `"bucket"`.
            note (`str`, *optional*):
                A note to attach to the item in the collection. The maximum size for a note is 500 characters.
            exists_ok (`bool`, *optional*):
                If `True`, do not raise an error if item already exists.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns: [`Collection`]

        Raises:
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.
            [`HfHubHTTPError`]:
                HTTP 404 if the item you try to add to the collection does not exist on the Hub.
            [`HfHubHTTPError`]:
                HTTP 409 if the item you try to add to the collection is already in the collection (and exists_ok=False)

        Example:

        ```py
        >>> from huggingface_hub import add_collection_item
        >>> collection = add_collection_item(
        ...     collection_slug="davanstrien/climate-64f99dc2a5067f6b65531bab",
        ...     item_id="pierre-loic/climate-news-articles",
        ...     item_type="dataset"
        ... )
        >>> collection.items[-1].item_id
        "pierre-loic/climate-news-articles"
        # ^item got added to the collection on last position

        # Add item with a note
        >>> add_collection_item(
        ...     collection_slug="davanstrien/climate-64f99dc2a5067f6b65531bab",
        ...     item_id="datasets/climate_fever",
        ...     item_type="dataset",
        ...     note="This dataset adopts the FEVER methodology that consists of 1,535 real-world claims regarding climate-change collected on the internet."
        ... )
        (...)
        ```
        """
        payload: dict[str, Any] = {"item": {"id": item_id, "type": item_type}}
        if note is not None:
            payload["note"] = note
        r = get_session().post(
            f"{self.endpoint}/api/collections/{collection_slug}/items",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if exists_ok and err.response.status_code == 409:
                # Item already exists and `exists_ok=True`
                return self.get_collection(collection_slug, token=token)
            else:
                raise
        return Collection(**{**r.json(), "endpoint": self.endpoint})

    def update_collection_item(
        self,
        collection_slug: str,
        item_object_id: str,
        *,
        note: str | None = None,
        position: int | None = None,
        token: bool | str | None = None,
    ) -> None:
        """Update an item in a collection.

        Args:
            collection_slug (`str`):
                Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            item_object_id (`str`):
                ID of the item in the collection. This is not the id of the item on the Hub (repo_id or paper id).
                It must be retrieved from a [`CollectionItem`] object. Example: `collection.items[0].item_object_id`.
            note (`str`, *optional*):
                A note to attach to the item in the collection. The maximum size for a note is 500 characters.
            position (`int`, *optional*):
                New position of the item in the collection.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import get_collection, update_collection_item

        # Get collection first
        >>> collection = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")

        # Update item based on its ID (add note + update position)
        >>> update_collection_item(
        ...     collection_slug="TheBloke/recent-models-64f9a55bb3115b4f513ec026",
        ...     item_object_id=collection.items[-1].item_object_id,
        ...     note="Newly updated model!",
        ...     position=0,
        ... )
        ```
        """
        payload = {"position": position, "note": note}
        r = get_session().patch(
            f"{self.endpoint}/api/collections/{collection_slug}/items/{item_object_id}",
            headers=self._build_hf_headers(token=token),
            # Only send not-none values to the API
            json={key: value for key, value in payload.items() if value is not None},
        )
        hf_raise_for_status(r)

    def delete_collection_item(
        self,
        collection_slug: str,
        item_object_id: str,
        *,
        missing_ok: bool = False,
        token: bool | str | None = None,
    ) -> None:
        """Delete an item from a collection.

        Args:
            collection_slug (`str`):
                Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.
            item_object_id (`str`):
                ID of the item in the collection. This is not the id of the item on the Hub (repo_id or paper id).
                It must be retrieved from a [`CollectionItem`] object. Example: `collection.items[0].item_object_id`.
            missing_ok (`bool`, *optional*):
                If `True`, do not raise an error if the item doesn't exist.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:

        ```py
        >>> from huggingface_hub import get_collection, delete_collection_item

        # Get collection first
        >>> collection = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")

        # Delete item based on its ID
        >>> delete_collection_item(
        ...     collection_slug="TheBloke/recent-models-64f9a55bb3115b4f513ec026",
        ...     item_object_id=collection.items[-1].item_object_id,
        ... )
        ```
        """
        r = get_session().delete(
            f"{self.endpoint}/api/collections/{collection_slug}/items/{item_object_id}",
            headers=self._build_hf_headers(token=token),
        )
        try:
            hf_raise_for_status(r)
        except HfHubHTTPError as err:
            if missing_ok and err.response.status_code == 404:
                # Item already deleted and `missing_ok=True`
                return
            else:
                raise

    ##########################
    # Manage access requests #
    ##########################

    @validate_hf_hub_args
    def list_pending_access_requests(
        self, repo_id: str, *, repo_type: str | None = None, token: bool | str | None = None
    ) -> Iterable[AccessRequest]:
        """
        Get pending access requests for a given gated repo.

        A pending request means the user has requested access to the repo but the request has not been processed yet.
        If the approval mode is automatic, this list should be empty. Pending requests can be accepted or rejected
        using [`accept_access_request`] and [`reject_access_request`].

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to get access requests for.
            repo_type (`str`, *optional*):
                The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[AccessRequest]`: An iterable of [`AccessRequest`] objects. Each item contains a `username`,
            `request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
            attribute will be populated with user's answers.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.

        Example:
        ```py
        >>> from huggingface_hub import list_pending_access_requests, accept_access_request

        # List pending requests
        >>> requests = list(list_pending_access_requests("meta-llama/Llama-2-7b"))
        >>> len(requests)
        411
        >>> requests[0]
        AccessRequest(
            username='clem',
            request_id='655f3a1c9e6b2d4f8a7c1e05',
            fullname='Clem 🤗',
            email='***',
            timestamp=datetime.datetime(2023, 11, 23, 18, 4, 53, 828000, tzinfo=datetime.timezone.utc),
            status='pending',
            fields=None,
        )

        # Accept Clem's request
        >>> accept_access_request("meta-llama/Llama-2-7b", "clem")
        ```
        """
        yield from self._list_access_requests(repo_id, "pending", repo_type=repo_type, token=token)

    @validate_hf_hub_args
    def list_accepted_access_requests(
        self, repo_id: str, *, repo_type: str | None = None, token: bool | str | None = None
    ) -> Iterable[AccessRequest]:
        """
        Get accepted access requests for a given gated repo.

        An accepted request means the user has requested access to the repo and the request has been accepted. The user
        can download any file of the repo. If the approval mode is automatic, this list should contains by default all
        requests. Accepted requests can be cancelled or rejected at any time using [`cancel_access_request`] and
        [`reject_access_request`]. A cancelled request will go back to the pending list while a rejected request will
        go to the rejected list. In both cases, the user will lose access to the repo.

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to get access requests for.
            repo_type (`str`, *optional*):
                The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[AccessRequest]`: An iterable of [`AccessRequest`] objects. Each item contains a `username`,
            `request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
            attribute will be populated with user's answers.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.

        Example:
        ```py
        >>> from huggingface_hub import list_accepted_access_requests

        >>> requests = list(list_accepted_access_requests("meta-llama/Llama-2-7b"))
        >>> len(requests)
        411
        >>> requests[0]
        AccessRequest(
            username='clem',
            request_id='655f3a1c9e6b2d4f8a7c1e05',
            fullname='Clem 🤗',
            email='***',
            timestamp=datetime.datetime(2023, 11, 23, 18, 4, 53, 828000, tzinfo=datetime.timezone.utc),
            status='accepted',
            fields=None,
        )
        ```
        """
        yield from self._list_access_requests(repo_id, "accepted", repo_type=repo_type, token=token)

    @validate_hf_hub_args
    def list_rejected_access_requests(
        self, repo_id: str, *, repo_type: str | None = None, token: bool | str | None = None
    ) -> Iterable[AccessRequest]:
        """
        Get rejected access requests for a given gated repo.

        A rejected request means the user has requested access to the repo and the request has been explicitly rejected
        by a repo owner (either you or another user from your organization). The user cannot download any file of the
        repo. Rejected requests can be accepted or cancelled at any time using [`accept_access_request`] and
        [`cancel_access_request`]. A cancelled request will go back to the pending list while an accepted request will
        go to the accepted list.

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to get access requests for.
            repo_type (`str`, *optional*):
                The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[AccessRequest]`: An iterable of [`AccessRequest`] objects. Each item contains a `username`,
            `request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
            attribute will be populated with user's answers.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.

        Example:
        ```py
        >>> from huggingface_hub import list_rejected_access_requests

        >>> requests = list(list_rejected_access_requests("meta-llama/Llama-2-7b"))
        >>> len(requests)
        411
        >>> requests[0]
        AccessRequest(
            username='clem',
            request_id='655f3a1c9e6b2d4f8a7c1e05',
            fullname='Clem 🤗',
            email='***',
            timestamp=datetime.datetime(2023, 11, 23, 18, 4, 53, 828000, tzinfo=datetime.timezone.utc),
            status='rejected',
            fields=None,
        )
        ```
        """
        yield from self._list_access_requests(repo_id, "rejected", repo_type=repo_type, token=token)

    def _list_access_requests(
        self,
        repo_id: str,
        status: Literal["accepted", "rejected", "pending"],
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> Iterable[AccessRequest]:
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        for request in paginate(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/user-access-request/{status}",
            params={},
            headers=self._build_hf_headers(token=token),
        ):
            user = request.get("user", {})  # not shared if repo is configured to hide usernames
            yield AccessRequest(
                username=user.get("user"),
                request_id=request["requestId"],
                fullname=user.get("fullname"),
                email=user.get("email"),
                status=request["status"],
                timestamp=parse_datetime(request["timestamp"]),
                fields=request.get("fields"),  # only if custom fields in form
            )

    @validate_hf_hub_args
    def cancel_access_request(
        self,
        repo_id: str,
        user: str | None = None,
        *,
        request_id: str | None = None,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Cancel an access request from a user for a given gated repo.

        A cancelled request will go back to the pending list and the user will lose access to the repo.

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to cancel access request for.
            user (`str`, *optional*):
                The username of the user which access request should be cancelled. Exactly one of `user` or
                `request_id` must be provided.
            request_id (`str`, *optional*):
                The id of the access request to cancel (see [`AccessRequest`]). Required when the repo is configured
                to not share usernames of requesters. Exactly one of `user` or `request_id` must be provided.
            repo_type (`str`, *optional*):
                The type of the repo to cancel access request for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.
            [`HfHubHTTPError`]:
                HTTP 404 if the user does not exist on the Hub.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request cannot be found.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request is already in the pending list.
        """
        self._handle_access_request(repo_id, user, request_id, "pending", repo_type=repo_type, token=token)

    @validate_hf_hub_args
    def accept_access_request(
        self,
        repo_id: str,
        user: str | None = None,
        *,
        request_id: str | None = None,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Accept an access request from a user for a given gated repo.

        Once the request is accepted, the user will be able to download any file of the repo and access the community
        tab. If the approval mode is automatic, you don't have to accept requests manually. An accepted request can be
        cancelled or rejected at any time using [`cancel_access_request`] and [`reject_access_request`].

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to accept access request for.
            user (`str`, *optional*):
                The username of the user which access request should be accepted. Exactly one of `user` or
                `request_id` must be provided.
            request_id (`str`, *optional*):
                The id of the access request to accept (see [`AccessRequest`]). Required when the repo is configured
                to not share usernames of requesters. Exactly one of `user` or `request_id` must be provided.
            repo_type (`str`, *optional*):
                The type of the repo to accept access request for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.
            [`HfHubHTTPError`]:
                HTTP 404 if the user does not exist on the Hub.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request cannot be found.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request is already in the accepted list.
        """
        self._handle_access_request(repo_id, user, request_id, "accepted", repo_type=repo_type, token=token)

    @validate_hf_hub_args
    def reject_access_request(
        self,
        repo_id: str,
        user: str | None = None,
        *,
        request_id: str | None = None,
        repo_type: str | None = None,
        rejection_reason: str | None,
        token: bool | str | None = None,
    ) -> None:
        """
        Reject an access request from a user for a given gated repo.

        A rejected request will go to the rejected list. The user cannot download any file of the repo. Rejected
        requests can be accepted or cancelled at any time using [`accept_access_request`] and [`cancel_access_request`].
        A cancelled request will go back to the pending list while an accepted request will go to the accepted list.

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to reject access request for.
            user (`str`, *optional*):
                The username of the user which access request should be rejected. Exactly one of `user` or
                `request_id` must be provided.
            request_id (`str`, *optional*):
                The id of the access request to reject (see [`AccessRequest`]). Required when the repo is configured
                to not share usernames of requesters. Exactly one of `user` or `request_id` must be provided.
            repo_type (`str`, *optional*):
                The type of the repo to reject access request for. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            rejection_reason (`str`, *optional*):
                Optional rejection reason that will be visible to the user (max 200 characters).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.
            [`HfHubHTTPError`]:
                HTTP 404 if the user does not exist on the Hub.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request cannot be found.
            [`HfHubHTTPError`]:
                HTTP 404 if the user access request is already in the rejected list.
        """
        self._handle_access_request(
            repo_id, user, request_id, "rejected", repo_type=repo_type, rejection_reason=rejection_reason, token=token
        )

    @validate_hf_hub_args
    def _handle_access_request(
        self,
        repo_id: str,
        user: str | None,
        request_id: str | None,
        status: Literal["accepted", "rejected", "pending"],
        repo_type: str | None = None,
        rejection_reason: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        if user is None and request_id is None:
            raise ValueError("One of `user` or `request_id` must be provided.")
        if user is not None and request_id is not None:
            raise ValueError("Cannot provide both `user` and `request_id`.")
        payload: dict[str, str | None] = {"user": user} if user is not None else {"requestId": request_id}
        payload["status"] = status

        if rejection_reason is not None:
            if status != "rejected":
                raise ValueError("`rejection_reason` can only be passed when rejecting an access request.")
            payload["rejectionReason"] = rejection_reason

        response = get_session().post(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/user-access-request/handle",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def grant_access(
        self, repo_id: str, user: str, *, repo_type: str | None = None, token: bool | str | None = None
    ) -> None:
        """
        Grant access to a user for a given gated repo.

        Granting access don't require for the user to send an access request by themselves. The user is automatically
        added to the accepted list meaning they can download the files You can revoke the granted access at any time
        using [`cancel_access_request`] or [`reject_access_request`].

        For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

        Args:
            repo_id (`str`):
                The id of the repo to grant access to.
            user (`str`):
                The username of the user to grant access.
            repo_type (`str`, *optional*):
                The type of the repo to grant access to. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 400 if the repo is not gated.
            [`HfHubHTTPError`]:
                HTTP 400 if the user already has access to the repo.
            [`HfHubHTTPError`]:
                HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
                or `admin` role in the organization the repo belongs to or if you passed a `read` token.
            [`HfHubHTTPError`]:
                HTTP 404 if the user does not exist on the Hub.
        """
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL

        response = get_session().post(
            f"{self.endpoint}/api/{repo_type}s/{repo_id}/user-access-request/grant",
            headers=self._build_hf_headers(token=token),
            json={"user": user},
        )
        hf_raise_for_status(response)
        return response.json()

    ###################
    # Manage webhooks #
    ###################

    @validate_hf_hub_args
    def get_webhook(self, webhook_id: str, *, token: bool | str | None = None) -> WebhookInfo:
        """Get a webhook by its id.

        Args:
            webhook_id (`str`):
                The unique identifier of the webhook to get.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`WebhookInfo`]:
                Info about the webhook.

        Example:
            ```python
            >>> from huggingface_hub import get_webhook
            >>> webhook = get_webhook("654bbbc16f2ec14d77f109cc")
            >>> print(webhook)
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                job=None,
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                secret="my-secret",
                domains=["repo", "discussion"],
                disabled=False,
            )
            ```
        """
        response = get_session().get(
            f"{self.endpoint}/api/settings/webhooks/{webhook_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhook_data = response.json()["webhook"]

        watched_items = [WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook_data["watched"]]

        webhook = WebhookInfo(
            id=webhook_data["id"],
            url=webhook_data.get("url"),
            job=JobSpec(**webhook_data["job"]) if webhook_data.get("job") else None,
            watched=watched_items,
            domains=webhook_data["domains"],
            secret=webhook_data.get("secret"),
            disabled=webhook_data["disabled"],
        )

        return webhook

    @validate_hf_hub_args
    def list_webhooks(self, *, token: bool | str | None = None) -> list[WebhookInfo]:
        """List all configured webhooks.

        Args:
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[WebhookInfo]`:
                List of webhook info objects.

        Example:
            ```python
            >>> from huggingface_hub import list_webhooks
            >>> webhooks = list_webhooks()
            >>> len(webhooks)
            2
            >>> webhooks[0]
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                secret="my-secret",
                domains=["repo", "discussion"],
                disabled=False,
            )
            ```
        """
        response = get_session().get(
            f"{self.endpoint}/api/settings/webhooks",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhooks_data = response.json()

        return [
            WebhookInfo(
                id=webhook["id"],
                url=webhook.get("url"),
                job=JobSpec(**webhook["job"]) if webhook.get("job") else None,
                watched=[WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook["watched"]],
                domains=webhook["domains"],
                secret=webhook.get("secret"),
                disabled=webhook["disabled"],
            )
            for webhook in webhooks_data
        ]

    @validate_hf_hub_args
    def create_webhook(
        self,
        *,
        url: str | None = None,
        job_id: str | None = None,
        watched: list[dict | WebhookWatchedItem],
        domains: list[constants.WEBHOOK_DOMAIN_T] | None = None,
        secret: str | None = None,
        secrets: dict[str, str] | None = None,
        token: bool | str | None = None,
    ) -> WebhookInfo:
        """Create a new webhook.

        The webhook can either send a payload to a URL, or trigger a Job to run on Hugging Face infrastructure.
        This function should be called with one of `url` or `job_id`, but not both.

        Args:
            url (`str`):
                URL to send the payload to.
            job_id (`str`):
                ID of the source Job to trigger with the webhook payload in the environment variable WEBHOOK_PAYLOAD.
                Additional environment variables are available for convenience: WEBHOOK_REPO_ID, WEBHOOK_REPO_TYPE and WEBHOOK_SECRET.
            watched (`list[WebhookWatchedItem]`):
                List of [`WebhookWatchedItem`] to be watched by the webhook. It can be users, orgs, models, datasets, spaces or buckets.
                Watched items can also be provided as plain dictionaries.
            domains (`list[Literal["repo", "discussion"]]`, optional):
                List of domains to watch. It can be "repo", "discussion" or both. Defaults to both.
            secret (`str`, optional):
                A secret to sign the payload with.
            secrets (`dict[str, str]`, optional):
                Secret environment variables for the Job triggered by the webhook (e.g. `{"HF_TOKEN": "hf_***"}`).
                Only valid with `job_id`. The source Job's secrets are not copied to the webhook, so pass them here.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`WebhookInfo`]:
                Info about the newly created webhook.

        Example:

            Create a webhook that sends a payload to a URL
            ```python
            >>> from huggingface_hub import create_webhook
            >>> payload = create_webhook(
            ...     watched=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
            ...     url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
            ...     domains=["repo", "discussion"],
            ...     secret="my-secret",
            ... )
            >>> print(payload)
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                job=None,
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                domains=["repo", "discussion"],
                secret="my-secret",
                disabled=False,
            )
            ```

            Run a Job and then create a webhook that triggers this Job
            ```python
            >>> from huggingface_hub import create_webhook, run_job
            >>> job = run_job(
            ...     image="ubuntu",
            ...     command=["bash", "-c", r"echo An event occurred in $WEBHOOK_REPO_ID: $WEBHOOK_PAYLOAD"],
            ... )
            >>> payload = create_webhook(
            ...     watched=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
            ...     job_id=job.id,
            ...     domains=["repo", "discussion"],
            ...     secret="my-secret",
            ... )
            >>> print(payload)
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                url=None,
                job=JobSpec(
                    docker_image='ubuntu',
                    space_id=None,
                    command=['bash', '-c', 'echo An event occurred in $WEBHOOK_REPO_ID: $WEBHOOK_PAYLOAD'],
                    arguments=[],
                    environment={},
                    secrets=[],
                    flavor='cpu-basic',
                    timeout=None,
                    tags=None,
                    arch=None
                ),
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                domains=["repo", "discussion"],
                secret="my-secret",
                disabled=False,
            )
            ```
        """
        watched_dicts = [asdict(item) if isinstance(item, WebhookWatchedItem) else item for item in watched]

        post_webhooks_json: dict = {
            "watched": watched_dicts,
            "domains": domains if domains is not None else list(get_args(constants.WEBHOOK_DOMAIN_T)),
        }
        if secret is not None:
            post_webhooks_json["secret"] = secret
        if url is not None and job_id is not None:
            raise ValueError("Set `url` or `job_id` but not both.")
        elif url is not None:
            post_webhooks_json["url"] = url
        elif job_id is not None:
            post_webhooks_json["jobSourceId"] = job_id
        else:
            raise ValueError("Missing argument for webhook: `url` or `job_id`.")
        if secrets is not None:
            if job_id is None:
                raise ValueError("`secrets` can only be set together with `job_id`.")
            post_webhooks_json["secrets"] = secrets

        response = get_session().post(
            f"{self.endpoint}/api/settings/webhooks",
            json=post_webhooks_json,
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhook_data = response.json()["webhook"]
        watched_items = [WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook_data["watched"]]

        webhook = WebhookInfo(
            id=webhook_data["id"],
            url=webhook_data.get("url"),
            job=JobSpec(**webhook_data["job"]) if webhook_data.get("job") else None,
            watched=watched_items,
            domains=webhook_data["domains"],
            secret=webhook_data.get("secret"),
            disabled=webhook_data["disabled"],
        )

        return webhook

    @validate_hf_hub_args
    def update_webhook(
        self,
        webhook_id: str,
        *,
        url: str | None = None,
        job_id: str | None = None,
        watched: list[dict | WebhookWatchedItem],
        domains: list[constants.WEBHOOK_DOMAIN_T],
        secret: str | None = None,
        secrets: dict[str, str] | None = None,
        token: bool | str | None = None,
    ) -> WebhookInfo:
        """Update an existing webhook.

        Pass the complete watched list, domains and destination, including values that have not changed.
        Provide exactly one of `url` or `job_id`.

        Args:
            webhook_id (`str`):
                The unique identifier of the webhook to be updated.
            url (`str`, optional):
                The URL to which the payload will be sent.
            job_id (`str`, optional):
                ID of the source Job to trigger with the webhook payload. Required when setting `secrets`.
            watched (`list[WebhookWatchedItem]`):
                List of items to watch. It can be users, orgs, models, datasets, or spaces.
                Refer to [`WebhookWatchedItem`] for more details. Watched items can also be provided as plain dictionaries.
            domains (`list[Literal["repo", "discussion"]]`):
                The domains to watch. This can include "repo", "discussion", or both.
            secret (`str`, optional):
                A secret to sign the payload with, providing an additional layer of security.
            secrets (`dict[str, str]`, optional):
                Secret environment variables for the Job triggered by the webhook. Listed keys replace the stored
                value, an empty string removes that secret, and omitted keys keep their stored value. Requires `job_id`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`WebhookInfo`]:
                Info about the updated webhook.

        Example:
            ```python
            >>> from huggingface_hub import update_webhook
            >>> updated_payload = update_webhook(
            ...     webhook_id="654bbbc16f2ec14d77f109cc",
            ...     url="https://new.webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
            ...     watched=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
            ...     domains=["repo"],
            ...     secret="my-secret",
            ... )
            >>> print(updated_payload)
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                job=None,
                url="https://new.webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                domains=["repo"],
                secret="my-secret",
                disabled=False,
            ```
        """
        if not watched or not domains:
            raise ValueError("`watched` and `domains` must both be non-empty.")
        watched_dicts = [asdict(item) if isinstance(item, WebhookWatchedItem) else item for item in watched]

        update_json: dict = {"watched": watched_dicts, "domains": domains}
        if bool(url) == bool(job_id):
            raise ValueError("Set exactly one of `url` or `job_id`.")
        if url is not None:
            update_json["url"] = url
        if job_id is not None:
            update_json["jobSourceId"] = job_id
        if secret is not None:
            update_json["secret"] = secret
        if secrets is not None:
            if job_id is None:
                raise ValueError("`secrets` can only be set together with `job_id`.")
            update_json["secrets"] = secrets

        response = get_session().post(
            f"{self.endpoint}/api/settings/webhooks/{webhook_id}",
            json=update_json,
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhook_data = response.json()["webhook"]

        watched_items = [WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook_data["watched"]]

        webhook = WebhookInfo(
            id=webhook_data["id"],
            url=webhook_data.get("url"),
            job=JobSpec(**webhook_data["job"]) if webhook_data.get("job") else None,
            watched=watched_items,
            domains=webhook_data["domains"],
            secret=webhook_data.get("secret"),
            disabled=webhook_data["disabled"],
        )

        return webhook

    @validate_hf_hub_args
    def enable_webhook(self, webhook_id: str, *, token: bool | str | None = None) -> WebhookInfo:
        """Enable a webhook (makes it "active").

        Args:
            webhook_id (`str`):
                The unique identifier of the webhook to enable.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`WebhookInfo`]:
                Info about the enabled webhook.

        Example:
            ```python
            >>> from huggingface_hub import enable_webhook
            >>> enabled_webhook = enable_webhook("654bbbc16f2ec14d77f109cc")
            >>> enabled_webhook
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                job=None,
                url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                domains=["repo", "discussion"],
                secret="my-secret",
                disabled=False,
            )
            ```
        """
        response = get_session().post(
            f"{self.endpoint}/api/settings/webhooks/{webhook_id}/enable",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhook_data = response.json()["webhook"]

        watched_items = [WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook_data["watched"]]

        webhook = WebhookInfo(
            id=webhook_data["id"],
            url=webhook_data.get("url"),
            job=JobSpec(**webhook_data["job"]) if webhook_data.get("job") else None,
            watched=watched_items,
            domains=webhook_data["domains"],
            secret=webhook_data.get("secret"),
            disabled=webhook_data["disabled"],
        )

        return webhook

    @validate_hf_hub_args
    def disable_webhook(self, webhook_id: str, *, token: bool | str | None = None) -> WebhookInfo:
        """Disable a webhook (makes it "disabled").

        Args:
            webhook_id (`str`):
                The unique identifier of the webhook to disable.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`WebhookInfo`]:
                Info about the disabled webhook.

        Example:
            ```python
            >>> from huggingface_hub import disable_webhook
            >>> disabled_webhook = disable_webhook("654bbbc16f2ec14d77f109cc")
            >>> disabled_webhook
            WebhookInfo(
                id="654bbbc16f2ec14d77f109cc",
                url="https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548",
                jon=None,
                watched=[WebhookWatchedItem(type="user", name="julien-c"), WebhookWatchedItem(type="org", name="HuggingFaceH4")],
                domains=["repo", "discussion"],
                secret="my-secret",
                disabled=True,
            )
            ```
        """
        response = get_session().post(
            f"{self.endpoint}/api/settings/webhooks/{webhook_id}/disable",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        webhook_data = response.json()["webhook"]

        watched_items = [WebhookWatchedItem(type=item["type"], name=item["name"]) for item in webhook_data["watched"]]

        webhook = WebhookInfo(
            id=webhook_data["id"],
            url=webhook_data.get("url"),
            job=JobSpec(**webhook_data["job"]) if webhook_data.get("job") else None,
            watched=watched_items,
            domains=webhook_data["domains"],
            secret=webhook_data.get("secret"),
            disabled=webhook_data["disabled"],
        )

        return webhook

    @validate_hf_hub_args
    def delete_webhook(self, webhook_id: str, *, token: bool | str | None = None) -> None:
        """Delete a webhook.

        Args:
            webhook_id (`str`):
                The unique identifier of the webhook to delete.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended
                method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `None`

        Example:
            ```python
            >>> from huggingface_hub import delete_webhook
            >>> delete_webhook("654bbbc16f2ec14d77f109cc")
            ```
        """
        response = get_session().delete(
            f"{self.endpoint}/api/settings/webhooks/{webhook_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    #############
    # Internals #
    #############

    def _build_hf_headers(
        self,
        token: bool | str | None = None,
        library_name: str | None = None,
        library_version: str | None = None,
        user_agent: dict | str | None = None,
    ) -> dict[str, str]:
        """
        Alias for [`build_hf_headers`] that uses the token from [`HfApi`] client
        when `token` is not provided.
        """
        if token is None:
            # Cannot do `token = token or self.token` as token can be `False`.
            token = self.token
        return build_hf_headers(
            token=token,
            library_name=library_name or self.library_name,
            library_version=library_version or self.library_version,
            user_agent=user_agent or self.user_agent,
            headers=self.headers,
        )

    def _prepare_folder_deletions(
        self,
        repo_id: str,
        repo_type: str | None,
        revision: str | None,
        path_in_repo: str,
        delete_patterns: list[str] | str | None,
        token: bool | str | None = None,
    ) -> list[CommitOperationDelete]:
        """Generate the list of Delete operations for a commit to delete files from a repo.

        List remote files and match them against the `delete_patterns` constraints. Returns a list of [`CommitOperationDelete`]
        with the matching items.

        Note: `.gitattributes` file is essential to make a repo work properly on the Hub. This file will always be
              kept even if it matches the `delete_patterns` constraints.
        """

        from ._commit_api import CommitOperationDelete

        if delete_patterns is None:
            # If no delete patterns, no need to list and filter remote files
            return []

        # List remote files
        filenames = self.list_repo_files(repo_id=repo_id, revision=revision, repo_type=repo_type, token=token)

        # Compute relative path in repo
        if path_in_repo and path_in_repo not in (".", "./"):
            path_in_repo = path_in_repo.strip("/") + "/"  # harmonize
            relpath_to_abspath = {
                file[len(path_in_repo) :]: file for file in filenames if file.startswith(path_in_repo)
            }
        else:
            relpath_to_abspath = {file: file for file in filenames}

        # Apply filter on relative paths and return
        return [
            CommitOperationDelete(path_in_repo=relpath_to_abspath[relpath], is_folder=False)
            for relpath in filter_repo_objects(relpath_to_abspath.keys(), allow_patterns=delete_patterns)
            if relpath_to_abspath[relpath] != ".gitattributes"
        ]

    def _prepare_upload_folder_additions(
        self,
        folder_path: str | Path,
        path_in_repo: str,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        repo_type: str | None = None,
        token: bool | str | None = None,
    ) -> list[CommitOperationAdd]:
        """Generate the list of Add operations for a commit to upload a folder.

        Files not matching the `allow_patterns` (allowlist) and `ignore_patterns` (denylist)
        constraints are discarded.
        """

        from ._commit_api import CommitOperationAdd

        folder_path = Path(folder_path).expanduser().resolve()
        if not folder_path.is_dir():
            raise ValueError(f"Provided path: '{folder_path}' is not a directory")

        # List files from folder
        relpath_to_abspath = {
            path.relative_to(folder_path).as_posix(): path
            for path in sorted(folder_path.glob("**/*"))  # sorted to be deterministic
            if path.is_file()
        }

        # Filter files
        # Patterns are applied on the path relative to `folder_path`. `path_in_repo` is prefixed after the filtering.
        filtered_repo_objects = list(
            filter_repo_objects(
                relpath_to_abspath.keys(), allow_patterns=allow_patterns, ignore_patterns=ignore_patterns
            )
        )

        prefix = f"{path_in_repo.strip('/')}/" if path_in_repo else ""

        # If updating a README.md file, make sure the metadata format is valid
        # It's better to fail early than to fail after all the files have been hashed.
        if "README.md" in filtered_repo_objects:
            self._validate_yaml(
                content=relpath_to_abspath["README.md"].read_text(encoding="utf8"),
                repo_type=repo_type,
                token=token,
            )
        return [
            CommitOperationAdd(
                path_or_fileobj=relpath_to_abspath[relpath],  # absolute path on disk
                path_in_repo=prefix + relpath,  # "absolute" path in repo
            )
            for relpath in filtered_repo_objects
        ]

    def _validate_yaml(self, content: str, *, repo_type: str | None = None, token: bool | str | None = None):
        """
        Validate YAML from `README.md`, used before file hashing and upload.

        Args:
            content (`str`):
                Content of `README.md` to validate.
            repo_type (`str`, *optional*):
                The type of the repo to grant access to. Must be one of `model`, `dataset` or `space`.
                Defaults to `model`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
              if YAML is invalid
        """
        repo_type = repo_type if repo_type is not None else constants.REPO_TYPE_MODEL
        headers = self._build_hf_headers(token=token)

        response = get_session().post(
            f"{self.endpoint}/api/validate-yaml",
            json={"content": content, "repoType": repo_type},
            headers=headers,
        )
        # Handle warnings (example: empty metadata)
        response_content = response.json()
        message = "\n".join([f"- {warning.get('message')}" for warning in response_content.get("warnings", [])])
        if message:
            warnings.warn(f"Warnings while validating metadata in README.md:\n{message}")

        # Raise on errors
        try:
            hf_raise_for_status(response)
        except BadRequestError as e:
            errors = response_content.get("errors", [])
            message = "\n".join([f"- {error.get('message')}" for error in errors])
            raise ValueError(f"Invalid metadata in README.md.\n{message}") from e

    def get_user_overview(self, username: str, token: bool | str | None = None) -> User:
        """
        Get an overview of a user on the Hub.

        Args:
            username (`str`):
                Username of the user to get an overview of.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `User`: A [`User`] object with the user's overview.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the user does not exist on the Hub.
        """
        r = get_session().get(
            f"{self.endpoint}/api/users/{username}/overview", headers=self._build_hf_headers(token=token)
        )
        hf_raise_for_status(r)
        return User(**r.json())

    @validate_hf_hub_args
    def get_organization_overview(self, organization: str, token: bool | str | None = None) -> Organization:
        """
        Get an overview of an organization on the Hub.

        Args:
            organization (`str`):
                Name of the organization to get an overview of.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved token, which is the recommended method
                for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Organization`: An [`Organization`] object with the organization's overview.

        Raises:
            [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError):
                HTTP 404 If the organization does not exist on the Hub.
        """
        r = get_session().get(
            f"{self.endpoint}/api/organizations/{organization}/overview",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        return Organization(**r.json())

    @validate_hf_hub_args
    def list_resource_groups(self, organization: str, *, token: bool | str | None = None) -> list[ResourceGroup]:
        """List the resource groups of an organization.

        Only the groups you administer are returned, or all groups if you are an admin of the organization.
        Fine-grained tokens need the "Write to resource groups" permission on the organization (without it, the list
        is empty).

        Args:
            organization (`str`):
                Name of the organization.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `list[ResourceGroup]`: the resource groups of the organization.

        Example:

        ```py
        >>> from huggingface_hub import list_resource_groups
        >>> [group.name for group in list_resource_groups("my-org")]
        ['research', 'production']
        ```
        """
        r = get_session().get(
            f"{self.endpoint}/api/organizations/{organization}/resource-groups",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        return [ResourceGroup(**group) for group in r.json()]

    def get_resource_group(
        self, organization: str, resource_group_id: str, *, token: bool | str | None = None
    ) -> ResourceGroup:
        """Get a resource group of an organization.

        Requires being an admin of the group or of the organization.

        Args:
            organization (`str`):
                Name of the organization.
            resource_group_id (`str`):
                ID of the resource group, as a 24-character hexadecimal string.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`ResourceGroup`]: the resource group, with its members and resources.
        """
        r = get_session().get(
            f"{self.endpoint}/api/organizations/{organization}/resource-groups/{resource_group_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        return ResourceGroup(**r.json())

    def create_resource_group(
        self,
        organization: str,
        name: str,
        *,
        description: str | None = None,
        users: dict[str, ResourceGroupRole_T] | None = None,
        repos: list[str] | None = None,
        auto_join_role: ResourceGroupRole_T | None = None,
        auto_join_scope: ResourceGroupAutoJoinScope_T | None = None,
        token: bool | str | None = None,
    ) -> ResourceGroup:
        """Create a resource group in an organization.

        Args:
            organization (`str`):
                Name of the organization.
            name (`str`):
                Name of the resource group.
            description (`str`, *optional*):
                Description of the resource group.
            users (`dict[str, str]`, *optional*):
                Members to add to the group, as a mapping of username to role (`"admin"`, `"write"`, `"contributor"`,
                `"read"`, `"no_access"` or `"inherit"`).
            repos (`list[str]`, *optional*):
                Repositories to assign to the group. Non-model repositories are prefixed by their type, e.g.
                `"datasets/my-org/my-data"`, `"spaces/my-org/my-space"`, `"buckets/my-org/my-bucket"` or
                `"containers/my-org/my-container"`. A repository already in another group is moved to this one.
            auto_join_role (`str`, *optional*):
                If set, organization members automatically join the group with this role.
            auto_join_scope (`str`, *optional*):
                Which members auto-join: `"all"` (default on the Hub) or `"read_plus"` (members with at least the read
                role in the organization). Requires `auto_join_role`.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`ResourceGroup`]: the created resource group.

        Example:

        ```py
        >>> from huggingface_hub import create_resource_group
        >>> group = create_resource_group(
        ...     "my-org", "research", users={"alice": "admin"}, repos=["my-org/my-model", "datasets/my-org/my-data"]
        ... )
        >>> group.id
        '66980ecfc1e12a49c8f0e42d'
        ```
        """
        if auto_join_scope is not None and auto_join_role is None:
            raise ValueError("`auto_join_scope` requires `auto_join_role`.")
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        if users:
            payload["users"] = [{"user": user, "role": role} for user, role in users.items()]
        if repos:
            payload["repos"] = [_resource_group_repo_payload(repo) for repo in repos]
        if auto_join_role is not None:
            auto_join: dict[str, Any] = {"enabled": True, "role": auto_join_role}
            if auto_join_scope is not None:
                auto_join["scope"] = auto_join_scope
            payload["autoJoin"] = auto_join
        r = get_session().post(
            f"{self.endpoint}/api/organizations/{organization}/resource-groups",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)
        return ResourceGroup(**r.json())

    def update_resource_group(
        self,
        organization: str,
        resource_group_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        spend_limits: dict[ResourceGroupSpendLimit_T, int | None] | None = None,
        token: bool | str | None = None,
    ) -> ResourceGroup:
        """Update the name, description or spend limits of a resource group.

        Requires being an admin of the group or of the organization.

        Args:
            organization (`str`):
                Name of the organization.
            resource_group_id (`str`):
                ID of the resource group, as a 24-character hexadecimal string.
            name (`str`, *optional*):
                New name of the resource group.
            description (`str`, *optional*):
                New description of the resource group.
            spend_limits (`dict[str, int | None]`, *optional*):
                Spend limits to set, in cents, keyed by `"total"`, `"inferenceProviders"`, `"spaces"`, `"jobs"` or
                `"endpoints"`. A `None` value removes that limit. Limits not listed are left unchanged.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`ResourceGroup`]: the updated resource group.

        Example:

        ```py
        >>> from huggingface_hub import update_resource_group
        >>> update_resource_group("my-org", "66980ecfc1e12a49c8f0e42d", spend_limits={"total": 50_000, "jobs": None})
        ```
        """
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        if spend_limits:
            payload["spendLimits"] = spend_limits
        r = get_session().patch(
            f"{self.endpoint}/api/organizations/{organization}/resource-groups/{resource_group_id}",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(r)
        return ResourceGroup(**r.json())

    def delete_resource_group(
        self, organization: str, resource_group_id: str, *, token: bool | str | None = None
    ) -> None:
        """Delete a resource group of an organization.

        Requires being an admin of the organization.

        Args:
            organization (`str`):
                Name of the organization.
            resource_group_id (`str`):
                ID of the resource group, as a 24-character hexadecimal string.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.
        """
        r = get_session().delete(
            f"{self.endpoint}/api/organizations/{organization}/resource-groups/{resource_group_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)

    def list_organization_followers(self, organization: str, token: bool | str | None = None) -> Iterable[User]:
        """
        List followers of an organization on the Hub.

        Args:
            organization (`str`):
                Name of the organization to get the followers of.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[User]`: A list of [`User`] objects with the followers of the organization.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the organization does not exist on the Hub.

        """
        for follower in paginate(
            path=f"{self.endpoint}/api/organizations/{organization}/followers",
            params={},
            headers=self._build_hf_headers(token=token),
        ):
            yield User(**follower)

    def list_organization_members(self, organization: str, token: bool | str | None = None) -> Iterable[User]:
        """
        List of members of an organization on the Hub.

        Args:
            organization (`str`):
                Name of the organization to get the members of.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[User]`: A list of [`User`] objects with the members of the organization.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the organization does not exist on the Hub.

        """
        for member in paginate(
            path=f"{self.endpoint}/api/organizations/{organization}/members",
            params={},
            headers=self._build_hf_headers(token=token),
        ):
            yield User(**member)

    def list_user_followers(self, username: str, token: bool | str | None = None) -> Iterable[User]:
        """
        Get the list of followers of a user on the Hub.

        Args:
            username (`str`):
                Username of the user to get the followers of.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[User]`: A list of [`User`] objects with the followers of the user.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the user does not exist on the Hub.

        """
        for follower in paginate(
            path=f"{self.endpoint}/api/users/{username}/followers",
            params={},
            headers=self._build_hf_headers(token=token),
        ):
            yield User(**follower)

    def list_user_following(self, username: str, token: bool | str | None = None) -> Iterable[User]:
        """
        Get the list of users followed by a user on the Hub.

        Args:
            username (`str`):
                Username of the user to get the users followed by.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[User]`: A list of [`User`] objects with the users followed by the user.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the user does not exist on the Hub.

        """
        for followed_user in paginate(
            path=f"{self.endpoint}/api/users/{username}/following",
            params={},
            headers=self._build_hf_headers(token=token),
        ):
            yield User(**followed_user)

    def list_papers(
        self,
        *,
        query: str | None = None,
        limit: int | None = None,
        token: bool | str | None = None,
    ) -> Iterable[PaperInfo]:
        """
        List daily papers on the Hugging Face Hub given a search query.

        Args:
            query (`str`, *optional*):
                A search query string to find papers.
                If provided, returns papers that match the query.
            limit (`int`, *optional*):
                The maximum number of papers to return.
            token (Union[bool, str, None], *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[PaperInfo]`: an iterable of [`huggingface_hub.hf_api.PaperInfo`] objects.

        Example:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()

        # List all papers with "attention" in their title
        >>> api.list_papers(query="attention")
        ```
        """
        path = f"{self.endpoint}/api/papers/search"
        params: dict[str, Any] = {}
        if query:
            params["q"] = query
        if limit is not None:
            params["limit"] = limit
        r = get_session().get(
            path,
            params=params,
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(r)
        for paper in r.json():
            yield PaperInfo(**paper)

    def paper_info(self, id: str) -> PaperInfo:
        """
        Get information for a paper on the Hub.

        Args:
            id (`str`, **optional**):
                ArXiv id of the paper.

        Returns:
            `PaperInfo`: A `PaperInfo` object.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the paper does not exist on the Hub.
        """
        path = f"{self.endpoint}/api/papers/{id}"
        r = get_session().get(path)
        hf_raise_for_status(r)
        return PaperInfo(**r.json())

    def read_paper(self, id: str) -> str:
        """
        Get the markdown content of a paper page on the Hub.

        Args:
            id (`str`):
                ArXiv id of the paper.

        Returns:
            `str`: The paper page content as markdown.

        Raises:
            [`HfHubHTTPError`]:
                HTTP 404 If the paper does not exist on the Hub.
        """
        path = f"{self.endpoint}/papers/{id}.md"
        r = get_session().get(path)
        hf_raise_for_status(r)
        return r.text

    def list_daily_papers(
        self,
        *,
        date: str | None = None,
        token: bool | str | None = None,
        week: str | None = None,
        month: str | None = None,
        submitter: str | None = None,
        sort: DailyPapersSort_T | None = None,
        p: int | None = None,
        limit: int | None = None,
    ) -> Iterable[PaperInfo]:
        """
        List the daily papers published on a given date on the Hugging Face Hub.

        Args:
            date (`str`, *optional*):
                Date in ISO format (YYYY-MM-DD) for which to fetch daily papers.
                Defaults to most recent ones.
            token (Union[bool, str, None], *optional*):
                A valid user access token (string). Defaults to the locally saved
                token. To disable authentication, pass `False`.
            week (`str`, *optional*):
                Week in ISO format (YYYY-Www) for which to fetch daily papers. Example, `2025-W09`.
            month (`str`, *optional*):
                Month in ISO format (YYYY-MM) for which to fetch daily papers. Example, `2025-02`.
            submitter (`str`, *optional*):
                Username of the submitter to filter daily papers.
            sort (`Literal["publishedAt", "trending"]`, *optional*):
                Sort order for the daily papers. Can be either by `publishedAt` or by `trending`.
                Defaults to `"publishedAt"`
            p (`int`, *optional*):
                Page number for pagination. Defaults to 0.
            limit (`int`, *optional*):
                Limit of papers to fetch. Defaults to 50.

        Returns:
            `Iterable[PaperInfo]`: an iterable of [`huggingface_hub.hf_api.PaperInfo`] objects.

        Example:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()
        >>> list(api.list_daily_papers(date="2025-10-29"))
        ```
        """
        path = f"{self.endpoint}/api/daily_papers"

        params = {
            k: v
            for k, v in {
                "p": p,
                "limit": limit,
                "sort": sort,
                "date": date,
                "week": week,
                "month": month,
                "submitter": submitter,
            }.items()
            if v is not None
        }

        r = get_session().get(path, params=params, headers=self._build_hf_headers(token=token))
        hf_raise_for_status(r)
        for paper in r.json():
            yield PaperInfo(**paper)

    @validate_hf_hub_args
    def submit_paper(
        self,
        paper_id: str,
        *,
        comment: str | None = None,
        media_urls: list[str] | None = None,
        project_page: str | None = None,
        github_repo: str | None = None,
        organization_id: str | None = None,
        token: bool | str | None = None,
    ) -> str:
        """
        Submit a paper to the Daily Papers feed on the Hugging Face Hub.

        The paper will be indexed from arXiv if it was not already indexed.

        <Tip warning={true}>

        A few limitations apply when submitting a paper to Daily Papers:
        - You must have at least one paper linked to your Hugging Face profile.
        - Papers cannot be submitted on weekends.
        - The number of submissions per day is limited.
        - Papers past their submission deadline can no longer be submitted.
        - The same paper cannot be submitted twice.

        The server raises an HTTP error when any of these conditions is not met.

        </Tip>

        Args:
            paper_id (`str`):
                The arXiv ID of the paper to submit (e.g. `"2501.12345"`).
            comment (`str`, *optional*):
                An optional comment to add to the paper's discussion.
            media_urls (`list[str]`, *optional*):
                An optional list of media URLs to attach to the submission.
            project_page (`str`, *optional*):
                An optional project page URL for the paper.
            github_repo (`str`, *optional*):
                An optional GitHub repository URL for the paper.
            organization_id (`str`, *optional*):
                An optional organization ID to associate the submission with.
            token (Union[bool, str, None], *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `str`: The URL of the submitted daily paper.

        Raises:
            [`HfHubHTTPError`]:
                If the submission criteria are not met (e.g. no existing paper on your
                profile, weekend submission, daily limit reached, submission deadline
                passed, or paper already submitted).

        Example:

        ```python
        >>> from huggingface_hub import HfApi

        >>> api = HfApi()
        >>> api.submit_paper("2501.12345", comment="Excited to share our work!")
        'https://huggingface.co/papers/2501.12345'
        ```
        """
        path = f"{self.endpoint}/api/papers/submit"
        payload: dict[str, Any] = {"paperId": paper_id}
        if comment is not None:
            payload["comment"] = comment
        if media_urls is not None:
            payload["mediaUrls"] = media_urls
        if project_page is not None:
            payload["projectPage"] = project_page
        if github_repo is not None:
            payload["githubRepo"] = github_repo
        if organization_id is not None:
            payload["organizationId"] = organization_id

        r = get_session().post(
            path,
            json=payload,
            headers=self._build_hf_headers(token=token),
            follow_redirects=False,
        )
        hf_raise_for_status(r)
        location = r.headers.get("Location")
        if location and location.startswith("/"):
            location = f"{self.endpoint}{location}"
        return location or f"{self.endpoint}/papers/{paper_id}"

    def auth_check(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        token: bool | str | None = None,
        write: bool = False,
    ) -> None:
        """
        Check if the provided user token has access to a specific repository on the Hugging Face Hub.

        This method verifies whether the user, authenticated via the provided token, has access to the specified
        repository. If the repository is not found or if the user lacks the required permissions to access it,
        the method raises an appropriate exception.

        Args:
            repo_id (`str`):
                The repository to check for access. Format should be `"user/repo_name"`.
                Example: `"user/my-cool-model"`.

            repo_type (`str`, *optional*):
                The type of the repository. Should be one of `"model"`, `"dataset"`, or `"space"`.
                If not specified, the default is `"model"`.

            token (`Union[bool, str, None]`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

            write (`bool`, *optional*):
                If `True`, checks whether the user has content write permission on the repository.
                If `False` (default), only checks for read access.

        Raises:
            [`~utils.RepositoryNotFoundError`]:
                Raised if the repository does not exist, is private, or the user does not have access. This can
                occur if the `repo_id` or `repo_type` is incorrect or if the repository is private but the user
                is not authenticated.

            [`~utils.GatedRepoError`]:
                Raised if the repository exists but is gated and the user is not authorized to access it.

        Example:
            Check if the user has access to a repository:

            ```python
            >>> from huggingface_hub import auth_check
            >>> from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

            try:
                auth_check("user/my-cool-model")
            except GatedRepoError:
                # Handle gated repository error
                print("You do not have permission to access this gated repository.")
            except RepositoryNotFoundError:
                # Handle repository not found error
                print("The repository was not found or you do not have access.")
            ```

            In this example:
            - If the user has access, the method completes successfully.
            - If the repository is gated or does not exist, appropriate exceptions are raised, allowing the user
            to handle them accordingly.
        """
        headers = self._build_hf_headers(token=token)
        if repo_type is None:
            repo_type = constants.REPO_TYPE_MODEL
        if repo_type not in constants.REPO_TYPES:
            raise ValueError(f"Invalid repo type, must be one of {constants.REPO_TYPES}")
        path = f"{self.endpoint}/api/{repo_type}s/{repo_id}/auth-check"
        if write:
            path = f"{path}/write"
        r = get_session().get(path, headers=headers)
        hf_raise_for_status(r)

    def run_job(
        self,
        *,
        image: str,
        command: list[str],
        env: dict[str, Any] | None = None,
        secrets: dict[str, Any] | None = None,
        flavor: JobHardware | str | None = None,
        timeout: int | float | str | None = None,
        scheduling_timeout: int | float | str | None = None,
        attempts: int | None = None,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        volumes: list[Volume] | None = None,
        expose: list[int] | None = None,
        expose_public: list[int] | None = None,
        ssh: bool = False,
        network_group: str | None = None,
        network_aliases: list[str] | None = None,
        resource_group_id: str | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """
        Run compute Jobs on Hugging Face infrastructure.

        Args:
            image (`str`):
                The Docker image to use.
                Examples: `"ubuntu"`, `"python:3.12"`, `"pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"`.
                Example with an image from a Space: `"hf.co/spaces/lhoestq/duckdb"`.

            command (`list[str]`):
                The command to run. Example: `["echo", "hello"]`.

            env (`dict[str, Any]`, *optional*):
                Defines the environment variables for the Job.

            secrets (`dict[str, Any]`, *optional*):
                Defines the secret environment variables for the Job.

            flavor (`str`, *optional*):
                Flavor for the hardware. See [`JobHardware`] for possible values.
                Defaults to `"cpu-basic"`.

            timeout (`Union[int, float, str]`, *optional*):
                Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days).
                Example: `300` or `"5m"` for 5 minutes.

            scheduling_timeout (`Union[int, float, str]`, *optional*):
                Max time to wait for hardware before the Job starts running. If the Job is still scheduling after
                that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`.

            attempts (`int`, *optional*):
                Maximum number of attempts, including the initial run. Defaults to 1. For example, 3 retries a
                failed Job up to 2 times.

            name (`str`, *optional*):
                A name for the Job. Stored as the `name` label. Cannot be passed together with a `name` key in
                `labels`. Names do not have to be unique. Defaults to a name derived from image and command (with a short hash suffix).

            labels (`dict[str, str]`, *optional*):
                Labels to attach to the job (key-value pairs).

            volumes (`list[Volume]`, *optional*):
                Hugging Face Buckets or Repos to mount as volumes in the job container.
                Each volume is a [`Volume`] with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`),
                `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`).

            expose (`list[int]`, *optional*):
                Container ports to expose through the jobs proxy. Each listed port is reachable
                on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always
                requires an HF token with read access to the job's namespace. Use `expose_public` for
                unauthenticated access.

            expose_public (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy without authentication. They don't need to be listed in
                `expose`.

            ssh (`bool`, *optional*):
                If True, the job's container is reachable over SSH at the URL given by `job.status.ssh_url`
                (e.g. `ssh <job_id>@ssh.hf.jobs`, or `hf jobs ssh <job_id>` from the CLI). Connecting requires
                write access to the job's namespace and an SSH public key registered on the Hub
                (https://huggingface.co/settings/keys). Defaults to False.

            network_group (`str`, *optional*):
                Name of a network group to join. Jobs in the same namespace and resource group sharing a group are
                placed together and can reach each other on every port. Inside each member,
                `HF_NETWORK_GROUP_HOSTNAME` resolves to every member of the group. Lowercase alphanumerics and dashes,
                46 characters max.

            network_aliases (`list[str]`, *optional*):
                Aliases this job claims in its network group. Members reach the jobs claiming an alias by the bare
                alias as hostname (e.g. `master`). Several jobs may claim the same alias. Lowercase alphanumerics and
                dashes, 40 characters max, at most 10 per job, unique within the job. Requires `network_group`.

            resource_group_id (`str`, *optional*):
                The ID of the resource group to create the Job in. Used to control access to resources within an
                organization and for cost attribution/spending-limit features. If not provided, the Job is created
                outside of any resource group.

            namespace (`str`, *optional*):
                The namespace where the Job will be created. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:
            Run your first Job:

            ```python
            >>> from huggingface_hub import run_job
            >>> run_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"])
            ```

            Run a GPU Job:

            ```python
            >>> from huggingface_hub import run_job
            >>> image = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
            >>> command = ["python", "-c", "import torch; print(f'This code ran with the following GPU: {torch.cuda.get_device_name()}')"]
            >>> run_job(image=image, command=command, flavor="a10g-small")
            ```

            Run a Job with volumes:

            ```python
            >>> from huggingface_hub import Volume, run_job
            >>> dataset_volume = Volume(type="dataset", source="HuggingFaceFW/fineweb", mount_path="/data")
            >>> output_bucket_volume = Volume(type="bucket", source="username/my-bucket", mount_path="/output")
            >>> image = "duckdb/duckdb"
            >>> command = ["duckdb", "-c", "COPY (SELECT * FROM '/data/**/*.parquet' LIMIT 5) TO '/output/first-rows.parquet'"]
            >>> run_job(image=image, command=command, volumes=[dataset_volume, output_bucket_volume])
            ```

        """
        if namespace is None:
            namespace = "me"  # resolved server-side to the authenticated user
        if name is None and not (labels and "name" in labels):
            name = _default_job_name_from_image(image, command)
        job_spec = _create_job_spec(
            image=image,
            command=command,
            env=env,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            scheduling_timeout=scheduling_timeout,
            attempts=attempts,
            name=name,
            labels=labels,
            volumes=volumes,
            expose=expose,
            expose_public=expose_public,
            ssh=ssh,
            network_group=network_group,
            network_aliases=network_aliases,
            resource_group_id=resource_group_id,
        )
        response = get_session().post(
            f"{self.endpoint}/api/jobs/{namespace}",
            json=job_spec,
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        job_info = response.json()
        return JobInfo(**job_info, endpoint=self.endpoint)

    def _fetch_running_job_sse(
        self,
        *,
        job_id: str,
        route: str,
        timeout: int,
        skip_previous_events_on_retry: bool,
        tolerated_status_codes: tuple[int, ...] = (),
        tolerated_exception_types: tuple[type[Exception], ...] = (),
        follow: bool = True,
        namespace: str | None = None,
        token: bool | str | None = None,
        params: dict[str, Any] | None = None,
    ) -> Iterable[dict[str, Any]]:
        if namespace is None:
            namespace = "me"

        def has_job_finished() -> bool:
            # We don't use http_backoff: this is the authoritative check that
            # decides whether to keep streaming.
            job_status_response = get_session().get(
                f"{self.endpoint}/api/jobs/{namespace}/{job_id}",
                headers=self._build_hf_headers(token=token),
            )
            hf_raise_for_status(job_status_response)
            job_status = job_status_response.json()
            return "status" in job_status and job_status["status"]["stage"] in TERMINAL_JOB_STAGES

        yield from self._stream_sse_events(
            url=f"{self.endpoint}/api/jobs/{namespace}/{job_id}/{route}",
            log_label=f"jobs /{route} for {job_id=}",
            timeout=timeout,
            follow=follow,
            token=token,
            skip_previous_events_on_retry=skip_previous_events_on_retry,
            tolerated_status_codes=tolerated_status_codes,
            tolerated_exception_types=tolerated_exception_types,
            on_iteration_end=has_job_finished,
            params=params,
        )

    def fetch_job_logs(
        self,
        *,
        job_id: str,
        namespace: str | None = None,
        follow: bool = False,
        tail: int | None = None,
        token: bool | str | None = None,
    ) -> Iterable[str]:
        """
        Fetch all the logs from a compute Job on Hugging Face infrastructure.

        Args:
            job_id (`str`):
                ID of the Job.

            namespace (`str`, *optional*):
                The namespace where the Job is running. Defaults to the current user's namespace.

            follow (`bool`, *optional*):
                If `True`, stream logs in real-time until the job completes (blocking).
                If `False` (default), fetch only the currently available logs and return immediately (non-blocking).

            tail (`int`, *optional*):
                Maximum number of lines to return from the logs. When combined with `follow=True`,
                starts from the last N lines and continues streaming new logs. When `follow=False`,
                returns only the last N lines from currently available logs.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            ```python
            >>> from huggingface_hub import fetch_job_logs, run_job
            >>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"])
            >>> for log in fetch_job_logs(job_id=job.id):
            ...     print(log)
            Hello from HF compute!

            >>> # Non-blocking: fetch only currently available logs
            >>> for log in fetch_job_logs(job_id=job.id, follow=False):
            ...     print(log)

            >>> # Stream logs starting from the last 100 lines
            >>> for log in fetch_job_logs(job_id=job.id, follow=True, tail=100):
            ...     print(log)
            ```
        """
        # - We need to retry because sometimes the /logs doesn't return logs when the job just started.
        #   (for example it can return only two lines: one for "Job started" and one empty line)
        # - Timeouts can happen in case of build errors
        # - ChunkedEncodingError can happen in case of stopped logging in the middle of streaming
        # - Infinite empty log stream can happen in case of build error
        #   (the logs stream is infinite and empty except for the Job started message)
        # - there is a ": keep-alive" every 30 seconds

        seconds_between_keep_alive = 30
        # When not following, use a short timeout: the server replays historical logs
        # quickly, then pauses waiting for new events (~30s keep-alive). 5 seconds is
        # enough to receive all buffered logs.
        timeout = 4 * seconds_between_keep_alive if follow else 5
        params = {"tail": tail} if tail is not None else None
        for event in self._fetch_running_job_sse(
            job_id=job_id,
            route="logs",
            timeout=timeout,
            skip_previous_events_on_retry=True,
            follow=follow,
            namespace=namespace,
            token=token,
            params=params,
        ):
            # timestamp = event["timestamp"]
            if not event["data"].startswith("===== Job started"):
                log = event["data"]
                yield log

    def fetch_job_metrics(
        self,
        *,
        job_id: str,
        namespace: str | None = None,
        follow: bool = False,
        token: bool | str | None = None,
    ) -> Iterable[dict[str, Any]]:
        """
        Fetch the live metrics from a compute Job on Hugging Face infrastructure.

        Args:
            job_id (`str`):
                ID of the Job.

            namespace (`str`, *optional*):
                The namespace where the Job is running. Defaults to the current user's namespace.

            follow (`bool`, *optional*):
                If `True`, stream metrics in real-time until the job completes (blocking).
                If `False` (default), fetch only the current metrics and return (non-blocking).

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            ```python
            >>> from huggingface_hub import fetch_job_metrics, run_job
            >>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"], flavor="a10g-small")
            >>> for metrics in fetch_job_metrics(job_id=job.id):
            ...     print(metrics)
            {
                "cpu_usage_pct": 0,
                "cpu_millicores": 3500,
                "memory_used_bytes": 1306624,
                "memory_total_bytes": 15032385536,
                "rx_bps": 0,
                "tx_bps": 0,
                "gpus": {
                    "882fa930": {
                        "utilization": 0,
                        "memory_used_bytes": 0,
                        "memory_total_bytes": 22836000000
                    }
                },
                "replica": "57vr7"
            }

            >>> # Stream metrics until the job completes
            >>> for metrics in fetch_job_metrics(job_id=job.id, follow=True):
            ...     print(metrics)
            ```
        """
        # - there is one "metric" event every second, like this:
        # event: metric
        # data: {"cpu_usage_pct":0,"cpu_millicores":3500,"memory_used_bytes":1417216,"memory_total_bytes":15032385536,"rx_bps":0,"tx_bps":0,"gpus":{"d901cd7f":{"utilization":0,"memory_used_bytes":0,"memory_total_bytes":22836000000}},"replica":"j6qz9"}
        # - the stream doesn't end when the job finishes, so we rely on timeouts (httpx2.NetworkError with Timeout as cause)
        # - httpx2.ReadTimeout can happen if the job is marked as running but the hardware is not available yet, that we can ignore
        # - it returns a 406 (previously a 500) if the job has already finished, we simply ignore it
        # - ChunkedEncodingError can happen in case of stopped logging in the middle of streaming
        # - there is a ": keep-alive" every 30 seconds
        seconds_between_events = 1
        metrics_stream = self._fetch_running_job_sse(
            job_id=job_id,
            route="metrics",
            timeout=10 * seconds_between_events,
            skip_previous_events_on_retry=False,
            tolerated_status_codes=(406, 500),
            namespace=namespace,
            token=token,
            follow=follow,
        )
        if follow:
            yield from metrics_stream
        else:  # the stream has no history: its first sample is the current one
            yield from itertools.islice(metrics_stream, 1)

    def list_jobs(
        self,
        *,
        status: list[JobStage | str] | JobStage | str | None = None,
        labels: dict[str, str] | None = None,
        timeout: int | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> Iterable[JobInfo]:
        """
        List compute Jobs on Hugging Face infrastructure.

        Args:
            status (`JobStage`, `str` or `list`, *optional*):
                Only return Jobs with the given status(es), e.g. `"RUNNING"` or `[JobStage.RUNNING, JobStage.SCHEDULING]`.
                See [`JobStage`] for possible values.

            labels (`dict[str, str]`, *optional*):
                Only return Jobs that have all the given `key=value` labels, e.g. `{"env": "prod", "team": "ml"}`.

            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.

            namespace (`str`, *optional*):
                The namespace from where it lists the jobs. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            `Iterable[JobInfo]`: an iterable of [`JobInfo`] objects.
        """
        if namespace is None:
            namespace = "me"
        params: list[tuple[str, Any]] = []
        if status is not None:
            statuses = [status] if isinstance(status, (str, JobStage)) else status
            params.extend(("stage", (s.value if isinstance(s, JobStage) else str(s)).upper()) for s in statuses)
        if labels is not None:
            params.extend(("label", f"{key}={value}") for key, value in labels.items())

        path = f"{self.endpoint}/api/jobs/{namespace}"
        headers = self._build_hf_headers(token=token)
        for job_info in paginate(path, params=params, headers=headers, timeout=timeout):
            yield JobInfo(**job_info, endpoint=self.endpoint)

    def list_jobs_hardware(self, token: bool | str | None = None) -> list[JobHardwareInfo]:
        """
        List available hardware options for Jobs on Hugging Face infrastructure.

        Returns:
            `list[JobHardwareInfo]`: A list of available hardware configurations.

        Example:

        ```python
        >>> from huggingface_hub import HfApi
        >>> api = HfApi()
        >>> hardware_list = api.list_jobs_hardware()
        >>> hardware_list[0]
        JobHardwareInfo(name='cpu-basic', pretty_name='CPU Basic', cpu='2 vCPU', ram='16 GB', ephemeral_storage='20 GB', accelerator=None, unit_cost_micro_usd=167, unit_cost_usd=0.000167, unit_label='minute', availability='available')
        >>> hardware_list[0].name
        'cpu-basic'

        # Filter GPU options
        >>> gpu_hardware = [hw for hw in hardware_list if hw.accelerator is not None]
        >>> gpu_hardware[0].accelerator.model
        'T4'
        ```
        """
        response = get_session().get(f"{self.endpoint}/api/jobs/hardware", headers=self._build_hf_headers(token=token))
        hf_raise_for_status(response)
        return [JobHardwareInfo(**hardware) for hardware in response.json()]

    def inspect_job(
        self,
        *,
        job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """
        Inspect a compute Job on Hugging Face infrastructure.

        Args:
            job_id (`str`):
                ID of the Job.

            namespace (`str`, *optional*):
                The namespace where the Job is running. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            ```python
            >>> from huggingface_hub import inspect_job, run_job
            >>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"])
            >>> inspect_job(job_id=job.id)
            JobInfo(
                id='68780d00bbe36d38803f645f',
                created_at=datetime.datetime(2025, 7, 16, 20, 35, 12, 808000, tzinfo=datetime.timezone.utc),
                docker_image='python:3.12',
                space_id=None,
                command=['python', '-c', "print('Hello from HF compute!')"],
                arguments=[],
                environment={},
                secrets={},
                flavor='cpu-basic',
                status=JobStatus(stage='RUNNING', message=None)
            )
            ```
        """
        if namespace is None:
            namespace = "me"
        response = get_session().get(
            f"{self.endpoint}/api/jobs/{namespace}/{job_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return JobInfo(**response.json(), endpoint=self.endpoint)

    @overload
    def wait_for_job(
        self,
        job_id: str,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        stages: list[JobStage] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo: ...

    @overload
    def wait_for_job(
        self,
        job_id: list[str],
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        stages: list[JobStage] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> list[JobInfo]: ...

    def wait_for_job(
        self,
        job_id: str | list[str],
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        stages: list[JobStage] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo | list[JobInfo]:
        """
        Wait until one or more compute Jobs on Hugging Face infrastructure reach a given stage.

        Each Job status is polled (with [`inspect_job`]) every `poll_interval` seconds until its stage is one
        of `stages` (terminal stages by default: `"COMPLETED"`, `"CANCELED"`, `"ERROR"` or `"DELETED"`). The
        final [`JobInfo`] is returned in all cases: a failed or canceled Job does **not** raise an exception —
        check `job.status.stage` to act on the outcome.

        Terminal stages always stop the wait, even when not listed in `stages`. This avoids waiting forever for
        a stage the Job will never reach (e.g. waiting for `"RUNNING"` on a Job that fails during scheduling).
        Transient errors (network errors, 408/429/5xx responses) are retried at the next poll.

        Args:
            job_id (`str` or `list[str]`):
                ID of the Job, or a list of Job IDs to wait for. If a list is passed, a list of [`JobInfo`]
                is returned (in the same order).

            timeout (`float`, *optional*):
                The maximum time to wait for the Job(s) to finish, in seconds. If `None`, will wait
                indefinitely.

            poll_interval (`float`, *optional*):
                The time to wait between each status check, in seconds. Defaults to 1s.

            stages (`list[JobStage]`, *optional*):
                The stages to wait for. Defaults to the terminal stages (`"COMPLETED"`, `"CANCELED"`,
                `"ERROR"`, `"DELETED"`). Pass e.g. `[JobStage.RUNNING]` to wait for the Job to start running.
                Terminal stages always stop the wait regardless of this value.

            namespace (`str`, *optional*):
                The namespace where the Job(s) are running. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`JobInfo`] or `list[JobInfo]`: the final Job info(s).

        Raises:
            `TimeoutError`:
                If at least one Job has not reached one of the target stages after `timeout` seconds.

        Example:

            ```python
            >>> from huggingface_hub import run_job, wait_for_job
            >>> job = run_job(image="python:3.12", command=["python", "-c", "print('Hello from HF compute!')"])
            >>> wait_for_job(job_id=job.id).status.stage
            'COMPLETED'
            ```
        """
        if timeout is not None and timeout < 0:
            raise ValueError("`timeout` cannot be negative.")
        if poll_interval <= 0:
            raise ValueError("`poll_interval` must be positive.")

        # Terminal stages always stop the wait, so a Job that never reaches the target stage doesn't hang.
        target_stages = set(stages) | set(TERMINAL_JOB_STAGES) if stages else set(TERMINAL_JOB_STAGES)

        if namespace is None:
            namespace = "me"
        deadline = None if timeout is None else time.monotonic() + timeout

        def _wait_single(single_job_id: str) -> JobInfo:
            stage = None
            while True:
                try:
                    job = self.inspect_job(job_id=single_job_id, namespace=namespace, token=token)
                    if job.status.stage in target_stages:
                        return job
                    stage = job.status.stage
                except Exception as err:
                    if not _is_transient_error(err):
                        raise
                    logger.warning(f"Transient error while waiting for Job '{single_job_id}', retrying: {err}")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= poll_interval:
                    # Don't poll again past the deadline: wait for it, then time out
                    time.sleep(max(remaining, 0))
                    raise TimeoutError(f"Job '{single_job_id}' is still in stage '{stage}' after {timeout} seconds.")
                time.sleep(poll_interval)

        if isinstance(job_id, str):
            return _wait_single(job_id)
        return [_wait_single(single_job_id) for single_job_id in job_id]

    def rerun_job(
        self,
        *,
        job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """Run a new Job using the existing Job's spec, including its retry and resource settings.

        Args:
            job_id (`str`):
                ID of the Job to rerun.
            namespace (`str`, *optional*):
                Namespace of the Job. Defaults to the current user's namespace.
            token (`bool` or `str`, *optional*):
                User access token. Defaults to the locally saved token.

        Returns:
            [`JobInfo`]: The newly started Job.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/jobs/{namespace}/{job_id}/duplicate",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return JobInfo(**response.json(), endpoint=self.endpoint)

    def cancel_job(
        self,
        *,
        job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Cancel a compute Job on Hugging Face infrastructure.

        Args:
            job_id (`str`):
                ID of the Job.

            namespace (`str`, *optional*):
                The namespace where the Job is running. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/jobs/{namespace}/{job_id}/cancel",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    def update_job_expose(
        self,
        *,
        job_id: str,
        expose: list[int] | None = None,
        expose_public: list[int] | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """Replace a running Job's exposed ports without rerunning it.

        `expose` and `expose_public` together form the complete port configuration: ports that are in neither list
        are closed. Pass neither to close all exposed ports.

        Args:
            job_id (`str`):
                ID of the running Job.
            expose (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy. Access requires an HF token with read access to the Job's
                namespace.
            expose_public (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy without authentication. They don't need to be listed in
                `expose`.
            namespace (`str`, *optional*):
                Namespace of the Job. Defaults to the current user's namespace.
            token (`bool` or `str`, *optional*):
                User access token. Defaults to the locally saved token.

        Returns:
            [`JobInfo`]: The updated Job.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().put(
            f"{self.endpoint}/api/jobs/{namespace}/{job_id}/expose",
            json=_build_expose_payload(expose, expose_public),
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return JobInfo(**response.json(), endpoint=self.endpoint)

    def update_job_labels(
        self,
        *,
        job_id: str,
        labels: dict[str, str],
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """
        Update labels of an existing Job.

        Replaces all existing user-provided labels with the new labels.

        Args:
            job_id (`str`):
                ID of the Job.

            labels (`dict[str, str]`):
                New labels to set on the job. Replaces all existing labels.
                Both keys and values must be max 100 characters and contain only
                alphanumeric characters, dashes, and underscores.

            namespace (`str`, *optional*):
                The namespace where the Job is running. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`JobInfo`]: The updated Job info.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().put(
            f"{self.endpoint}/api/jobs/{namespace}/{job_id}/labels",
            headers=self._build_hf_headers(token=token),
            json={"labels": labels},
        )
        hf_raise_for_status(response)
        return JobInfo(**response.json(), endpoint=self.endpoint)

    @experimental
    def run_uv_job(
        self,
        script: str,
        *,
        script_args: list[str] | None = None,
        dependencies: list[str] | None = None,
        python: str | None = None,
        image: str | None = None,
        env: dict[str, Any] | None = None,
        secrets: dict[str, Any] | None = None,
        flavor: JobHardware | str | None = None,
        timeout: int | float | str | None = None,
        scheduling_timeout: int | float | str | None = None,
        attempts: int | None = None,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        volumes: list[Volume] | None = None,
        expose: list[int] | None = None,
        expose_public: list[int] | None = None,
        ssh: bool = False,
        network_group: str | None = None,
        network_aliases: list[str] | None = None,
        resource_group_id: str | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """
        Run a UV script Job on Hugging Face infrastructure.

        > [!WARNING]
        > Unlike `hf jobs uv run`, this method ignores the optional `[tool.hf-jobs]` table a UV script can
        > carry in its PEP 723 header (see the [Jobs guide](../guides/jobs#ship-the-launch-config-with-the-script)):
        > the launch configuration has to be passed explicitly here.

        Args:
            script (`str`):
                Path or URL of the UV script, or a command.

            script_args (`list[str]`, *optional*):
                Arguments to pass to the script or command.

            dependencies (`list[str]`, *optional*):
                Dependencies to use to run the UV script.

            python (`str`, *optional*):
                Use a specific Python version. Default is 3.12.

            image (`str`, *optional*, defaults to "ghcr.io/astral-sh/uv:python3.12-bookworm"):
                Use a custom Docker image with `uv` installed.

            env (`dict[str, Any]`, *optional*):
                Defines the environment variables for the Job.

            secrets (`dict[str, Any]`, *optional*):
                Defines the secret environment variables for the Job.

            flavor (`str`, *optional*):
                Flavor for the hardware. See [`JobHardware`] for possible values.
                Defaults to `"cpu-basic"`.

            timeout (`Union[int, float, str]`, *optional*):
                Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days).
                Example: `300` or `"5m"` for 5 minutes.

            scheduling_timeout (`Union[int, float, str]`, *optional*):
                Max time to wait for hardware before the Job starts running. If the Job is still scheduling after
                that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`.

            attempts (`int`, *optional*):
                Maximum number of attempts, including the initial run. Defaults to 1.

            name (`str`, *optional*):
                A name for the Job. Stored as the `name` label. Cannot be passed together with a `name` key in
                `labels`. Names do not have to be unique. Defaults to a name derived from script and its arguments (with a short hash suffix).

            labels (`dict[str, str]`, *optional*):
                Labels to attach to the job (key-value pairs).

            volumes (`list[Volume]`, *optional*):
                Hugging Face Buckets or Repos to mount as volumes in the job container.
                Each volume is a [`Volume`] with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`),
                `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`).

            expose (`list[int]`, *optional*):
                Container ports to expose through the jobs proxy. Each listed port is reachable
                on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always
                requires an HF token with read access to the job's namespace. Use `expose_public` for
                unauthenticated access.

            expose_public (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy without authentication. They don't need to be listed in
                `expose`.

            ssh (`bool`, *optional*):
                If True, the job's container is reachable over SSH at the URL given by `job.status.ssh_url`
                (e.g. `ssh <job_id>@ssh.hf.jobs`, or `hf jobs ssh <job_id>` from the CLI). Connecting requires
                write access to the job's namespace and an SSH public key registered on the Hub
                (https://huggingface.co/settings/keys). Defaults to False.

            network_group (`str`, *optional*):
                Name of a network group to join. Jobs in the same namespace and resource group sharing a group are
                placed together and can reach each other on every port. Inside each member,
                `HF_NETWORK_GROUP_HOSTNAME` resolves to every member of the group. Lowercase alphanumerics and dashes,
                46 characters max.

            network_aliases (`list[str]`, *optional*):
                Aliases this job claims in its network group. Members reach the jobs claiming an alias by the bare
                alias as hostname (e.g. `master`). Several jobs may claim the same alias. Lowercase alphanumerics and
                dashes, 40 characters max, at most 10 per job, unique within the job. Requires `network_group`.

            resource_group_id (`str`, *optional*):
                The ID of the resource group to create the Job in. Used to control access to resources within an
                organization and for cost attribution/spending-limit features. If not provided, the Job is created
                outside of any resource group.

            namespace (`str`, *optional*):
                The namespace where the Job will be created. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            Run a script from a URL:

            ```python
            >>> from huggingface_hub import run_uv_job
            >>> script = "https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py"
            >>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
            >>> run_uv_job(script, script_args=script_args, dependencies=["trl"], flavor="a10g-small")
            ```

            Run a local script:

            ```python
            >>> from huggingface_hub import run_uv_job
            >>> script = "my_sft.py"
            >>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
            >>> run_uv_job(script, script_args=script_args, dependencies=["trl"], flavor="a10g-small")
            ```

            Run a command:

            ```python
            >>> from huggingface_hub import run_uv_job
            >>> script = "lighteval"
            >>> script_args= ["endpoint", "inference-providers", "model_name=openai/gpt-oss-20b,provider=auto", "lighteval|gsm8k|0|0"]
            >>> run_uv_job(script, script_args=script_args, dependencies=["lighteval"], flavor="a10g-small")
            ```

            Mount volumes, e.g. to save model checkpoints during training:

            ```python
            >>> from huggingface_hub import Volume, run_uv_job
            >>> script = "my_sft.py"
            >>> script_args = ["--output_dir", "/training-outputs/training-v3-final", ...]
            >>> checkpoints_bucket = Volume(type="bucket", source="username/my-bucket", mount_path="/training-outputs")
            >>> run_uv_job(script, script_args=script_args, volumes=[checkpoints_bucket])
            ```
        """
        image = image or DEFAULT_UV_IMAGE
        env = env or {}
        secrets = secrets or {}

        if name is None and not (labels and "name" in labels):
            name = _default_job_name_from_script(script, script_args or [])

        # Build command
        command, env, secrets, extra_volumes = self._create_uv_command_env_and_secrets(
            script=script,
            script_args=script_args,
            dependencies=dependencies,
            python=python,
            env=env,
            secrets=secrets,
            namespace=namespace,
            token=token,
            volumes=volumes,
        )
        if extra_volumes:
            volumes = (volumes or []) + extra_volumes
        # Create RunCommand args
        return self.run_job(
            image=image,
            command=command,
            env=env,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            scheduling_timeout=scheduling_timeout,
            attempts=attempts,
            name=name,
            labels=labels,
            volumes=volumes,
            expose=expose,
            expose_public=expose_public,
            ssh=ssh,
            network_group=network_group,
            network_aliases=network_aliases,
            resource_group_id=resource_group_id,
            namespace=namespace,
            token=token,
        )

    def create_scheduled_job(
        self,
        *,
        image: str,
        command: list[str],
        schedule: str,
        suspend: bool | None = None,
        concurrency: bool | None = None,
        env: dict[str, Any] | None = None,
        secrets: dict[str, Any] | None = None,
        flavor: JobHardware | str | None = None,
        timeout: int | float | str | None = None,
        scheduling_timeout: int | float | str | None = None,
        attempts: int | None = None,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        volumes: list[Volume] | None = None,
        expose: list[int] | None = None,
        expose_public: list[int] | None = None,
        resource_group_id: str | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> ScheduledJobInfo:
        """
        Create scheduled compute Jobs on Hugging Face infrastructure.

        Args:
            image (`str`):
                The Docker image to use.
                Examples: `"ubuntu"`, `"python:3.12"`, `"pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"`.
                Example with an image from a Space: `"hf.co/spaces/lhoestq/duckdb"`.

            command (`list[str]`):
                The command to run. Example: `["echo", "hello"]`.

            schedule (`str`):
                One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a
                CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday).

            suspend (`bool`, *optional*):
                If True, the scheduled Job is suspended (paused).  Defaults to False.

            concurrency (`bool`, *optional*):
                If True, multiple instances of this Job can run concurrently. Defaults to False.

            env (`dict[str, Any]`, *optional*):
                Defines the environment variables for the Job.

            secrets (`dict[str, Any]`, *optional*):
                Defines the secret environment variables for the Job.

            flavor (`str`, *optional*):
                Flavor for the hardware. See [`JobHardware`] for possible values.
                Defaults to `"cpu-basic"`.

            timeout (`Union[int, float, str]`, *optional*):
                Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days).
                Example: `300` or `"5m"` for 5 minutes.

            scheduling_timeout (`Union[int, float, str]`, *optional*):
                Max time to wait for hardware before the Job starts running. If the Job is still scheduling after
                that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`.

            attempts (`int`, *optional*):
                Maximum number of attempts for each run, including the initial attempt. Defaults to 1.

            name (`str`, *optional*):
                A name for the scheduled Job. Stored as the `name` label. Cannot be passed together with a `name`
                key in `labels`. Names do not have to be unique. Defaults to a name derived from image and command (with a short hash suffix).

            labels (`dict[str, str]`, *optional*):
                Labels to attach to the job (key-value pairs).

            volumes (`list[Volume]`, *optional*):
                Hugging Face Buckets or Repos to mount as volumes in the job container.
                Each volume is a [`Volume`] with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`),
                `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`).

            expose (`list[int]`, *optional*):
                Container ports to expose through the jobs proxy. Each listed port is reachable
                on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always
                requires an HF token with read access to the job's namespace. Use `expose_public` for
                unauthenticated access.

            expose_public (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy without authentication. They don't need to be listed in
                `expose`.

            resource_group_id (`str`, *optional*):
                The ID of the resource group to create the scheduled Job in. Used to control access to resources
                within an organization and for cost attribution/spending-limit features. If not provided, the
                scheduled Job is created outside of any resource group.

            namespace (`str`, *optional*):
                The namespace where the Job will be created. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:
            Create your first scheduled Job:

            ```python
            >>> from huggingface_hub import create_scheduled_job
            >>> create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"], schedule="@hourly")
            ```

            Use a CRON schedule expression:

            ```python
            >>> from huggingface_hub import create_scheduled_job
            >>> create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('this runs every 5min')"], schedule="*/5 * * * *")
            ```

            Create a scheduled GPU Job:

            ```python
            >>> from huggingface_hub import create_scheduled_job
            >>> image = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
            >>> command = ["python", "-c", "import torch; print(f'This code ran with the following GPU: {torch.cuda.get_device_name()}')"]
            >>> create_scheduled_job(image=image, command=command, flavor="a10g-small", schedule="@hourly")
            ```

        """
        if namespace is None:
            namespace = "me"
        if name is None and not (labels and "name" in labels):
            name = _default_job_name_from_image(image, command)

        # prepare payload to send to HF Jobs API
        job_spec = _create_job_spec(
            image=image,
            command=command,
            env=env,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            scheduling_timeout=scheduling_timeout,
            attempts=attempts,
            name=name,
            labels=labels,
            volumes=volumes,
            expose=expose,
            expose_public=expose_public,
            resource_group_id=resource_group_id,
        )
        input_json: dict[str, Any] = {
            "jobSpec": job_spec,
            "schedule": schedule,
        }
        if concurrency is not None:
            input_json["concurrency"] = concurrency
        if suspend is not None:
            input_json["suspend"] = suspend
        response = get_session().post(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}",
            json=input_json,
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        scheduled_job_info = response.json()
        return ScheduledJobInfo(**scheduled_job_info)

    def list_scheduled_jobs(
        self,
        *,
        labels: dict[str, str] | None = None,
        timeout: int | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> list[ScheduledJobInfo]:
        """
        List scheduled compute Jobs on Hugging Face infrastructure.

        Args:
            labels (`dict[str, str]`, *optional*):
                Only return scheduled Jobs that have all the given `key=value` labels, e.g.
                `{"env": "prod", "team": "ml"}`.

            timeout (`float`, *optional*):
                Whether to set a timeout for the request to the Hub.

            namespace (`str`, *optional*):
                The namespace from where it lists the jobs. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            `list[ScheduledJobInfo]`: a list of [`ScheduledJobInfo`] objects.
        """
        if namespace is None:
            namespace = "me"
        params: dict[str, Any] = {}
        if labels:
            # The endpoint only supports a single `label` filter server-side. Send the first one to keep the
            # payload small, then filter the remaining ones client-side.
            key, value = next(iter(labels.items()))
            params["label"] = f"{key}={value}"
        response = get_session().get(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}",
            headers=self._build_hf_headers(token=token),
            params=params or None,
            timeout=timeout,
        )
        hf_raise_for_status(response)
        scheduled_jobs = [ScheduledJobInfo(**scheduled_job_info) for scheduled_job_info in response.json()]
        if labels:
            scheduled_jobs = [
                scheduled_job
                for scheduled_job in scheduled_jobs
                if all((scheduled_job.job_spec.labels or {}).get(key) == value for key, value in labels.items())
            ]
        return scheduled_jobs

    def inspect_scheduled_job(
        self,
        *,
        scheduled_job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> ScheduledJobInfo:
        """
        Inspect a scheduled compute Job on Hugging Face infrastructure.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            ```python
            >>> from huggingface_hub import inspect_scheduled_job, create_scheduled_job
            >>> scheduled_job = create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('Hello from HF compute!')"], schedule="@hourly")
            >>> inspect_scheduled_job(scheduled_job_id=scheduled_job.id)
            ```
        """
        if namespace is None:
            namespace = "me"
        response = get_session().get(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return ScheduledJobInfo(**response.json())

    def delete_scheduled_job(
        self,
        *,
        scheduled_job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Delete a scheduled compute Job on Hugging Face infrastructure.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().delete(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    def suspend_scheduled_job(
        self,
        *,
        scheduled_job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Suspend (pause) a scheduled compute Job on Hugging Face infrastructure.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}/suspend",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    def resume_scheduled_job(
        self,
        *,
        scheduled_job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """
        Resume (unpause) a scheduled compute Job on Hugging Face infrastructure.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}/resume",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)

    def update_scheduled_job_schedule(
        self,
        *,
        scheduled_job_id: str,
        schedule: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> ScheduledJobInfo:
        """
        Change when an existing scheduled Job runs.

        Only the schedule is updated: the Job spec, labels and suspended state are kept. To run the scheduled Job once
        right now without changing its schedule, use [`trigger_scheduled_job`] instead.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            schedule (`str`):
                One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a
                CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday).

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`ScheduledJobInfo`]: The updated scheduled Job info.

        Example:

            ```python
            >>> from huggingface_hub import update_scheduled_job_schedule
            >>> scheduled_job = update_scheduled_job_schedule(scheduled_job_id="6abb8dc9c617607c354d45f4", schedule="@daily")
            >>> scheduled_job.schedule
            '@daily'
            ```
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}/schedule",
            json={"schedule": schedule},
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return ScheduledJobInfo(**response.json())

    def trigger_scheduled_job(
        self,
        *,
        scheduled_job_id: str,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> JobInfo:
        """
        Trigger a scheduled Job to run immediately.

        This triggers one immediate run of the scheduled job's spec. It does **not** modify the schedule
        and does **not** affect the next scheduled run. If an instance is already running and the scheduled
        job does not allow concurrent runs, the request is rejected (HTTP 409).

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`JobInfo`]: Info about the triggered run.

        Raises:
            [`~utils.HfHubHTTPError`]:
                HTTP 409 if another instance is already running and `concurrency` is disabled on the scheduled job.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().post(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}/run",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return JobInfo(**response.json(), endpoint=self.endpoint)

    def update_scheduled_job_labels(
        self,
        *,
        scheduled_job_id: str,
        labels: dict[str, str],
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> ScheduledJobInfo:
        """
        Update labels of an existing scheduled Job.

        Replaces all existing user-provided labels with the new labels.

        Args:
            scheduled_job_id (`str`):
                ID of the scheduled Job.

            labels (`dict[str, str]`):
                New labels to set on the scheduled job. Replaces all existing labels.
                Both keys and values must be max 100 characters and contain only
                alphanumeric characters, dashes, and underscores.

            namespace (`str`, *optional*):
                The namespace where the scheduled Job is. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`ScheduledJobInfo`]: The updated scheduled Job info.
        """
        if namespace is None:
            namespace = "me"
        response = get_session().put(
            f"{self.endpoint}/api/scheduled-jobs/{namespace}/{scheduled_job_id}/labels",
            headers=self._build_hf_headers(token=token),
            json={"labels": labels},
        )
        hf_raise_for_status(response)
        return ScheduledJobInfo(**response.json())

    @experimental
    def create_scheduled_uv_job(
        self,
        script: str,
        *,
        script_args: list[str] | None = None,
        schedule: str,
        suspend: bool | None = None,
        concurrency: bool | None = None,
        dependencies: list[str] | None = None,
        python: str | None = None,
        image: str | None = None,
        env: dict[str, Any] | None = None,
        secrets: dict[str, Any] | None = None,
        flavor: JobHardware | str | None = None,
        timeout: int | float | str | None = None,
        scheduling_timeout: int | float | str | None = None,
        attempts: int | None = None,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        volumes: list[Volume] | None = None,
        expose: list[int] | None = None,
        expose_public: list[int] | None = None,
        resource_group_id: str | None = None,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> ScheduledJobInfo:
        """
        Run a UV script Job on Hugging Face infrastructure.

        > [!WARNING]
        > Unlike `hf jobs uv run`, this method ignores the optional `[tool.hf-jobs]` table a UV script can
        > carry in its PEP 723 header (see the [Jobs guide](../guides/jobs#ship-the-launch-config-with-the-script)):
        > the launch configuration has to be passed explicitly here.

        Args:
            script (`str`):
                Path or URL of the UV script, or a command.

            script_args (`list[str]`, *optional*):
                Arguments to pass to the script, or a command.

            schedule (`str`):
                One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a
                CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday).

            suspend (`bool`, *optional*):
                If True, the scheduled Job is suspended (paused).  Defaults to False.

            concurrency (`bool`, *optional*):
                If True, multiple instances of this Job can run concurrently. Defaults to False.

            dependencies (`list[str]`, *optional*):
                Dependencies to use to run the UV script.

            python (`str`, *optional*):
                Use a specific Python version. Default is 3.12.

            image (`str`, *optional*, defaults to "ghcr.io/astral-sh/uv:python3.12-bookworm"):
                Use a custom Docker image with `uv` installed.

            env (`dict[str, Any]`, *optional*):
                Defines the environment variables for the Job.

            secrets (`dict[str, Any]`, *optional*):
                Defines the secret environment variables for the Job.

            flavor (`str`, *optional*):
                Flavor for the hardware. See [`JobHardware`] for possible values.
                Defaults to `"cpu-basic"`.

            timeout (`Union[int, float, str]`, *optional*):
                Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days).
                Example: `300` or `"5m"` for 5 minutes.

            scheduling_timeout (`Union[int, float, str]`, *optional*):
                Max time to wait for hardware before the Job starts running. If the Job is still scheduling after
                that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`.

            attempts (`int`, *optional*):
                Maximum number of attempts for each run, including the initial attempt. Defaults to 1.

            name (`str`, *optional*):
                A name for the scheduled Job. Stored as the `name` label. Cannot be passed together with a `name`
                key in `labels`. Names do not have to be unique. Defaults to a name derived from script and its arguments (with a short hash suffix).

            labels (`dict[str, str]`, *optional*):
                Labels to attach to the job (key-value pairs).

            volumes (`list[Volume]`, *optional*):
                Hugging Face Buckets or Repos to mount as volumes in the job container.
                Each volume is a [`Volume`] with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`),
                `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`).

            expose (`list[int]`, *optional*):
                Container ports to expose through the jobs proxy. Each listed port is reachable
                on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always
                requires an HF token with read access to the job's namespace. Use `expose_public` for
                unauthenticated access.

            expose_public (`list[int]`, *optional*):
                Ports to expose through the Jobs proxy without authentication. They don't need to be listed in
                `expose`.

            resource_group_id (`str`, *optional*):
                The ID of the resource group to create the scheduled Job in. Used to control access to resources
                within an organization and for cost attribution/spending-limit features. If not provided, the
                scheduled Job is created outside of any resource group.

            namespace (`str`, *optional*):
                The namespace where the Job will be created. Defaults to the current user's namespace.

            token (`bool` or `str`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Example:

            Schedule a script from a URL:

            ```python
            >>> from huggingface_hub import create_scheduled_uv_job
            >>> script = "https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py"
            >>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
            >>> create_scheduled_uv_job(script, script_args=script_args, dependencies=["trl"], flavor="a10g-small", schedule="@weekly")
            ```

            Schedule a local script:

            ```python
            >>> from huggingface_hub import create_scheduled_uv_job
            >>> script = "my_sft.py"
            >>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
            >>> create_scheduled_uv_job(script, script_args=script_args, dependencies=["trl"], flavor="a10g-small", schedule="@weekly")
            ```

            Schedule a command:

            ```python
            >>> from huggingface_hub import create_scheduled_uv_job
            >>> script = "lighteval"
            >>> script_args= ["endpoint", "inference-providers", "model_name=openai/gpt-oss-20b,provider=auto", "lighteval|gsm8k|0|0"]
            >>> create_scheduled_uv_job(script, script_args=script_args, dependencies=["lighteval"], flavor="a10g-small", schedule="@weekly")
            ```
        """
        image = image or DEFAULT_UV_IMAGE
        if name is None and not (labels and "name" in labels):
            name = _default_job_name_from_script(script, script_args or [])

        # Build command
        command, env, secrets, extra_volumes = self._create_uv_command_env_and_secrets(
            script=script,
            script_args=script_args,
            dependencies=dependencies,
            python=python,
            env=env,
            secrets=secrets,
            namespace=namespace,
            token=token,
            volumes=volumes,
        )
        if extra_volumes:
            volumes = (volumes or []) + extra_volumes
        # Create RunCommand args
        return self.create_scheduled_job(
            image=image,
            command=command,
            schedule=schedule,
            suspend=suspend,
            concurrency=concurrency,
            env=env,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            scheduling_timeout=scheduling_timeout,
            attempts=attempts,
            name=name,
            labels=labels,
            volumes=volumes,
            expose=expose,
            expose_public=expose_public,
            resource_group_id=resource_group_id,
            namespace=namespace,
            token=token,
        )

    def _create_uv_command_env_and_secrets(
        self,
        *,
        script: str,
        script_args: list[str] | None,
        dependencies: list[str] | None,
        python: str | None,
        env: dict[str, Any] | None,
        secrets: dict[str, Any] | None,
        namespace: str | None,
        token: bool | str | None,
        volumes: list[Volume] | None = None,
    ) -> tuple[list[str], dict[str, Any], dict[str, Any], list[Volume]]:
        env = env or {}
        secrets = secrets or {}

        # Build command
        uv_args = []
        if dependencies:
            for dependency in dependencies:
                uv_args += ["--with", dependency]
        if python:
            uv_args += ["--python", python]
        script_args = script_args or []

        # Find the local files to pass to the job
        # `os.path.isfile` returns False for arguments too long to be a path (e.g. a JSON string),
        # while `Path.is_file` raises OSError on Python < 3.14
        local_files_to_include = {candidate for candidate in [script] + script_args if os.path.isfile(candidate)}
        # Fail early for missing scripts or config files
        missing_local_files = {
            candidate
            for candidate in [script] + script_args
            if not os.path.isfile(candidate)
            and Path(candidate).suffix in [".py", ".sh", ".yaml", ".yml", ".toml"]
            and not candidate.startswith("https://")
            and not candidate.startswith("http://")
        }
        if missing_local_files:
            raise FileNotFoundError(", ".join(missing_local_files))

        if len(local_files_to_include) == 0:
            # Direct URL execution or command - no upload needed
            command = ["uv", "run"] + uv_args + [script] + script_args
            return command, env, secrets, []

        # Find appropriate remote file names
        remote_to_local_file_names: dict[str, str] = {}
        for local_file_to_include in local_files_to_include:
            local_file_path = Path(local_file_to_include)
            # Sanitize spaces for predictable remote paths
            remote_file_path = Path(local_file_path.name.replace(" ", "_"))
            if remote_file_path.name in remote_to_local_file_names:
                for i in itertools.count():
                    remote_file_name = remote_file_path.with_stem(remote_file_path.stem + f"({i})").name
                    if remote_file_name not in remote_to_local_file_names:
                        remote_to_local_file_names[remote_file_name] = local_file_to_include
                        break
            else:
                remote_to_local_file_names[remote_file_path.name] = local_file_to_include
        local_to_remote_file_names = {
            local_file_to_include: remote_file_name
            for remote_file_name, local_file_to_include in remote_to_local_file_names.items()
        }

        # Local files are shipped to the job via a bucket mounted at /data.
        existing_mount_paths = {v.mount_path for v in (volumes or [])}
        if constants.HF_JOBS_ARTIFACTS_MOUNT_PATH in existing_mount_paths:
            raise ValueError(
                f"Mount path {constants.HF_JOBS_ARTIFACTS_MOUNT_PATH!r} is reserved for Jobs artifacts when running local scripts. Mount your volume at a different path."
            )

        # The bucket id ends up in the job spec, so it needs the real namespace (not "me")
        if namespace is None:
            namespace = self.whoami(token=token)["name"]
        extra_volumes = self._upload_scripts_to_bucket(
            namespace=namespace,
            remote_to_local_file_names=remote_to_local_file_names,
            token=token,
        )
        # Rewrite script and script_args to reference the mounted path. The bucket
        # volume is scoped to the per-job subfolder (via `Volume.path`), so the job
        # container sees the uploaded files directly at the mount root.
        mount_path = constants.HF_JOBS_ARTIFACTS_MOUNT_PATH
        if script in local_to_remote_file_names:
            script = f"{mount_path}/{local_to_remote_file_names[script]}"
        script_args = [
            f"{mount_path}/{local_to_remote_file_names[arg]}" if arg in local_to_remote_file_names else arg
            for arg in script_args
        ]
        command = ["uv", "run"] + uv_args + [script] + script_args
        return command, env, secrets, extra_volumes

    def _upload_scripts_to_bucket(
        self,
        *,
        namespace: str,
        remote_to_local_file_names: dict[str, str],
        token: bool | str | None,
    ) -> list[Volume]:
        """Upload script files to a per-job subfolder in the artifacts bucket.

        Creates a bucket `/jobs-artifacts` (if it doesn't exist) and uploads
        each script to `{timestamp}-{random}/{remote_name}` inside it. Returns a
        [`Volume`] scoped to that bucket subfolder. Volume is in read-write mode so the Job can save data back to this bucket.
        """
        bucket_id = f"{namespace}/{constants.HF_JOBS_ARTIFACTS_BUCKET_NAME}"
        subfolder_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{token_hex(3)}"

        bucket_url = self.create_bucket(bucket_id=bucket_id, exist_ok=True, token=token, private=True)

        add_ops: list[tuple[str | Path | bytes, str]] = [
            (Path(local_path), f"{subfolder_id}/{remote_name}")
            for remote_name, local_path in remote_to_local_file_names.items()
        ]
        self.batch_bucket_files(bucket_id=bucket_id, add=add_ops, token=token)
        logger.info(f"Your script and Job artifacts will be saved in this bucket: {bucket_url.url}")

        volume = Volume(
            type="bucket",
            source=bucket_id,
            mount_path=constants.HF_JOBS_ARTIFACTS_MOUNT_PATH,
            path=subfolder_id,
            read_only=False,
        )
        return [volume]

    def sync_job_volume(
        self,
        source: str | Path,
        mount_path: str,
        *,
        remote_name: str | None = None,
        read_only: bool = True,
        namespace: str | None = None,
        token: bool | str | None = None,
    ) -> Volume:
        """Sync a local directory to a bucket and return a [`Volume`] ready to mount in a Job.

        Files are uploaded to a subfolder of the `{namespace}/jobs-artifacts` bucket (auto-created as
        private; a warning is emitted if it already exists and is public) using the same sync logic
        as [`sync_bucket`]: re-syncing the same directory only
        uploads new or modified files. By default the subfolder name is derived from the directory
        path and the machine's hostname, so repeated calls from the same directory reuse the same
        remote folder. Pass `remote_name` to use a fixed name instead.

        Note that the data is *copied* to the bucket, not mounted live: changes made locally after
        the sync are not visible to the Job (re-run `sync_job_volume` to update), and the volume is
        mounted read-only by default. To retrieve data written by a Job to a read-write volume, sync
        the bucket folder back with [`sync_bucket`]. If the source directory is empty (e.g. an output
        directory), a placeholder `.keep` file is uploaded so the volume can still be mounted.

        Args:
            source (`str` or `Path`):
                Path to a local directory to sync.
            mount_path (`str`):
                Mount path inside the Job container, e.g. `"/inputs"`. Must start with `/`.
            remote_name (`str`, *optional*):
                Name of the bucket subfolder to sync to. Defaults to a `{dirname}-{hash}` name derived
                from the source path and the machine's hostname.
            read_only (`bool`, *optional*, defaults to `True`):
                Mount the volume read-only in the Job. Pass `False` to let the Job write back to the
                bucket folder (e.g. to retrieve outputs with [`sync_bucket`] afterwards).
            namespace (`str`, *optional*):
                The namespace owning the `jobs-artifacts` bucket. Defaults to the current user's
                namespace. Use the same namespace as the Job that will mount the volume.
            token (`Union[bool, str, None]`, *optional*):
                A valid user access token. If not provided, the locally saved token will be used, which is the
                recommended authentication method. Set to `False` to disable authentication.
                Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

        Returns:
            [`Volume`]: A bucket volume scoped to the synced subfolder, to pass in the `volumes` list
            of [`run_job`], [`run_uv_job`], [`create_scheduled_job`] or [`create_scheduled_uv_job`].

        Example:
            ```python
            >>> from huggingface_hub import run_uv_job, sync_job_volume

            # Upload ./training-data once, then run multiple jobs against it
            >>> volume = sync_job_volume("./training-data", "/data")
            >>> run_uv_job("train.py", script_args=["--learning-rate", "0.01"], volumes=[volume])
            >>> run_uv_job("train.py", script_args=["--learning-rate", "0.05"], volumes=[volume])

            # Read-write volume to retrieve outputs after the job completes
            >>> volume = sync_job_volume("./outputs", "/outputs", read_only=False)
            >>> job = run_uv_job("process.py", volumes=[volume])
            ```
        """
        if not mount_path.startswith("/"):
            raise ValueError(
                f"Mount path must be an absolute path inside the container (e.g. '/data'), got {mount_path!r}."
            )
        source_path = Path(source).expanduser()
        if not source_path.is_dir():
            raise ValueError(f"Source must be an existing local directory: '{source}'.")

        if namespace is None:
            namespace = self.whoami(token=token)["name"]
        bucket_id = f"{namespace}/{constants.HF_JOBS_ARTIFACTS_BUCKET_NAME}"
        folder = remote_name or _derive_job_volume_name(source_path)

        # The jobs-artifacts bucket holds user scripts and data, so it must be private. A new bucket
        # is created private here; if it already exists we cannot change its visibility, so warn when
        # it is public instead of silently uploading the data to a publicly accessible bucket.
        self.create_bucket(bucket_id=bucket_id, exist_ok=True, private=True, token=token)
        if not self.bucket_info(bucket_id=bucket_id, token=token).private:
            warnings.warn(
                f"Bucket '{bucket_id}' already exists and is public: data synced for the Job will be "
                f"publicly accessible. Make it private from {self.endpoint}/buckets/{bucket_id}.",
                UserWarning,
            )
        self.sync_bucket(str(source_path), f"hf://buckets/{bucket_id}/{folder}", token=token)
        if not any(path.is_file() for path in source_path.rglob("*")):
            # A folder cannot be empty in a bucket, and mounting a non-existent folder fails the Job.
            # Upload a placeholder file so an empty directory (e.g. an output dir) can still be mounted.
            self.batch_bucket_files(bucket_id, add=[(b"", f"{folder}/.keep")], token=token)

        return Volume(type="bucket", source=bucket_id, mount_path=mount_path, path=folder, read_only=read_only)

    @validate_hf_hub_args
    def create_bucket(
        self,
        bucket_id: str,
        *,
        private: bool | None = None,
        visibility: Literal["public", "private"] | None = None,
        resource_group_id: str | None = None,
        region: REPO_REGIONS | None = None,
        description: str | None = None,
        exist_ok: bool = False,
        token: bool | str | None = None,
    ) -> BucketUrl:
        """Create a bucket on the Hub.

        Args:
            bucket_id (`str`):
                A namespace (user or an organization) and a bucket name separated by a `/`.
                If no namespace is provided, the bucket will be created in the current user's namespace.
            private (`bool`, *optional*):
                Whether to make the bucket private. If `None` (default), the bucket will be public unless the
                organization's default is private. Cannot be passed together with `visibility`.
            visibility (`Literal["public", "private"]`, *optional*):
                Visibility of the bucket. Can be `"public"` or `"private"`. If `None` (default), the bucket will be
                public unless the organization's default is private.
            resource_group_id (`str`, *optional*):
                Resource group in which to create the bucket. Resource groups are only available for Enterprise Hub
                organizations and allow to define which members of the organization can access the resource. The ID
                of a resource group can be found in the URL of the resource's page on the Hub
                (e.g. `"66670e5163145ca562cb1988"`). To learn more about resource groups, see
                https://huggingface.co/docs/hub/en/security-resource-groups.
            region (`Literal["us", "eu"]`, *optional*):
                Cloud region in which to create the bucket. Can be one of `"us"` or `"eu"`. If not specified, the bucket will be
                created in the default region. Requires Team plan or above.
            description (`str`, *optional*):
                Free-text description of the bucket (max 500 characters).
            exist_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if the bucket already exists.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`BucketUrl`]: URL to the newly created bucket containing
            attributes like `endpoint`, `namespace`, and `bucket_id`.

        Example:
            ```python
            >>> from huggingface_hub import create_bucket

            >>> url = create_bucket(bucket_id="my-bucket")
            >>> url.bucket_id
            'user/my-bucket'
            >>> url.url
            'https://huggingface.co/buckets/user/my-bucket'
            >>> url.uri.to_uri()
            'hf://buckets/user/my-bucket'

            >>> create_bucket(bucket_id="my-bucket", private=True, exist_ok=True)
            BucketUrl(...)

            >>> create_bucket(bucket_id="my-bucket", region="us")
            BucketUrl(...)

            >>> create_bucket(bucket_id="my-bucket", description="Training checkpoints")
            BucketUrl(...)
            ```
        """
        from ._buckets import BucketUrl, _parse_bucket_uri

        resolved_visibility = _resolve_repo_visibility(private=private, visibility=visibility, repo_type="bucket")

        payload: dict[str, Any] = {}
        if resolved_visibility is not None:
            payload["visibility"] = resolved_visibility
        if resource_group_id is not None:
            payload["resourceGroupId"] = resource_group_id
        if region is not None:
            payload["region"] = region
        if description is not None:
            payload["description"] = description

        if "/" not in bucket_id:
            namespace, name = "me", bucket_id  # "me" namespace refers to the current user
        else:
            parsed = _parse_bucket_uri(bucket_id)
            if parsed.path_in_repo:
                raise ValueError(f"Invalid bucket ID: {bucket_id}")
            namespace, name = parsed.id.split("/")

        response = get_session().post(
            f"{self.endpoint}/api/buckets/{namespace}/{name}",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        try:
            hf_raise_for_status(response)
        except HfHubHTTPError as err:
            if exist_ok and err.response.status_code == 409:
                # Bucket already exists and `exist_ok=True`
                pass
            elif exist_ok and err.response.status_code in (401, 403):
                # 401 -> if JWT token without create bucket scope
                # 403 -> if no write permission on the namespace
                # In both cases, bucket might already exist
                try:
                    self.bucket_info(bucket_id=bucket_id, token=token)
                    return BucketUrl(f"{self.endpoint}/buckets/{bucket_id}", endpoint=self.endpoint)
                except HfHubHTTPError:
                    raise err
            else:
                raise
        return BucketUrl(response.json()["url"], endpoint=self.endpoint)

    @validate_hf_hub_args
    def bucket_info(
        self,
        bucket_id: str,
        *,
        token: bool | str | None = None,
    ) -> BucketInfo:
        """Get information about a specific bucket on the Hub.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`BucketInfo`]: The bucket information.

        Raises:
            [`~errors.BucketNotFoundError`]: If the bucket cannot be found. This may be because it doesn't exist,
            or because it is set to `private` and you do not have access.

        Example:
            ```python
            >>> from huggingface_hub import bucket_info
            >>> info = bucket_info(bucket_id="Wauplin/first-bucket")
            >>> info.id
            'Wauplin/first-bucket'
            >>> info.private
            False
            >>> info.created_at
            datetime.datetime(2026, 2, 6, 17, 37, 57, tzinfo=datetime.timezone.utc)
            >>> info.size
            551879671
            >>> info.total_files
            12
            ```
        """
        from ._buckets import BucketInfo

        response = get_session().get(
            f"{self.endpoint}/api/buckets/{bucket_id}",
            headers=self._build_hf_headers(token=token),
        )
        hf_raise_for_status(response)
        return BucketInfo(**response.json())

    @validate_hf_hub_args
    def list_buckets(
        self,
        namespace: str | None = None,
        *,
        search: str | None = None,
        token: bool | str | None = None,
    ) -> Iterable[BucketInfo]:
        """List buckets on the Hub under a certain namespace.

        Args:
            namespace (`str`, *optional*):
                List buckets under this namespace (user or organization). Defaults to listing user's buckets.
            search (`str`, *optional*):
                A search string to filter bucket names.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[BucketInfo]`: An iterable of [`BucketInfo`] objects.

        Example:
            ```python
            >>> from huggingface_hub import list_buckets
            >>> for bucket in list_buckets(): # lists buckets in the user's namespace
            ...     print(bucket)

            >>> for bucket in list_buckets(namespace="huggingface"): # lists buckets in the "huggingface" organization
            ...     print(bucket)

            >>> for bucket in list_buckets(search="my-prefix"): # filter buckets by name
            ...     print(bucket)
            ```
        """
        from ._buckets import BucketInfo

        if namespace is None:
            namespace = "me"
        params: dict[str, Any] = {}
        if search is not None:
            params["search"] = search
        for item in paginate(
            f"{self.endpoint}/api/buckets/{namespace}", params=params, headers=self._build_hf_headers(token=token)
        ):
            yield BucketInfo(**item)

    @validate_hf_hub_args
    def delete_bucket(
        self,
        bucket_id: str,
        *,
        missing_ok: bool = False,
        token: bool | str | None = None,
    ) -> None:
        """Delete a bucket from the Hub.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            missing_ok (`bool`, *optional*, defaults to `False`):
                If `True`, do not raise an error if the bucket does not exist.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`~errors.BucketNotFoundError`]: If the bucket cannot be found and `missing_ok` is set to `False` (default).

        Example:
            ```python
            >>> from huggingface_hub import delete_bucket
            >>> delete_bucket(bucket_id="Wauplin/first-bucket")
            >>> delete_bucket(bucket_id="Wauplin/first-bucket", missing_ok=True)
            ```
        """
        response = get_session().delete(
            f"{self.endpoint}/api/buckets/{bucket_id}",
            headers=self._build_hf_headers(token=token),
        )

        try:
            hf_raise_for_status(response)
        except HfHubHTTPError as e:
            if e.response.status_code != 404 or not missing_ok:
                raise

    @validate_hf_hub_args
    def move_bucket(
        self,
        from_id: str,
        to_id: str,
        *,
        token: bool | str | None = None,
    ) -> None:
        """Move a bucket from "namespace1/repo_name1" to "namespace2/repo_name2"

        Note there are certain limitations. For more information about moving
        repositories, please see
        https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo.

        Args:
            from_id (`str`):
                A namespace (user or an organization) and a bucket name separated
                by a `/`. Original bucket identifier (e.g. `"username/my-bucket"`).
            to_id (`str`):
                A namespace (user or an organization) and a bucket name separated
                by a `/`. Final bucket identifier (e.g. `"username/new-bucket-name"`
                or `"organization/my-bucket"`).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`~errors.BucketNotFoundError`]:
                If the source bucket cannot be found. This may be because it doesn't exist,
                or because it is set to `private` and you do not have access.

        Example:
            ```python
            >>> from huggingface_hub import move_bucket

            >>> # Rename a bucket within the same namespace
            >>> move_bucket(from_id="username/old-name", to_id="username/new-name")

            >>> # Transfer a bucket to an organization
            >>> move_bucket(from_id="username/my-bucket", to_id="my-org/my-bucket")
            ```
        """
        if len(from_id.split("/")) != 2:
            raise ValueError(f"Invalid repo_id: {from_id}. It should have a namespace (:namespace:/:repo_name:)")

        if len(to_id.split("/")) != 2:
            raise ValueError(f"Invalid repo_id: {to_id}. It should have a namespace (:namespace:/:repo_name:)")

        json_payload = {"fromRepo": from_id, "toRepo": to_id, "type": "bucket"}

        path = f"{self.endpoint}/api/repos/move"
        headers = self._build_hf_headers(token=token)
        response = get_session().post(path, headers=headers, json=json_payload)
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def update_bucket_settings(
        self,
        bucket_id: str,
        *,
        private: bool | None = None,
        description: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        """Update the settings of a bucket on the Hub.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            private (`bool`, *optional*):
                Whether to make the bucket private. If `None` (default), the visibility is not changed.
            description (`str`, *optional*):
                Free-text description of the bucket (max 500 characters). Pass an empty string to remove it.
                If `None` (default), the description is not changed.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`~errors.BucketNotFoundError`]: If the bucket cannot be found. This may be because it doesn't exist,
            or because it is set to `private` and you do not have access.
            `ValueError`: If neither `private` nor `description` is provided.

        Example:
            ```python
            >>> from huggingface_hub import update_bucket_settings

            >>> # Make a bucket private
            >>> update_bucket_settings(bucket_id="Wauplin/first-bucket", private=True)

            >>> # Set its description
            >>> update_bucket_settings(bucket_id="Wauplin/first-bucket", description="Training checkpoints")

            >>> # Remove the description
            >>> update_bucket_settings(bucket_id="Wauplin/first-bucket", description="")
            ```
        """
        payload: dict[str, Any] = {}
        if private is not None:
            payload["private"] = private
        if description is not None:
            payload["description"] = description
        if not payload:
            raise ValueError("At least one of `private` or `description` must be provided.")

        response = get_session().put(
            f"{self.endpoint}/api/buckets/{bucket_id}/settings",
            headers=self._build_hf_headers(token=token),
            json=payload,
        )
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def list_bucket_tree(
        self,
        bucket_id: str,
        prefix: str | None = None,
        *,
        recursive: bool | None = None,
        token: str | bool | None = None,
    ) -> Iterable[BucketFile | BucketFolder]:
        """List files in a bucket.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            prefix (`str`, *optional*):
                Filter results to files whose path starts with this prefix.
            recursive (`bool`, *optional*):
                If `True`, list files recursively. If `False` (default), list files and directories only at root.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[Union[BucketFile, BucketFolder]]`: An iterable of [`BucketFile`] and [`BucketFolder`] objects
             containing file and directory information (path, etc.).

        Example:
            ```python
            >>> from huggingface_hub import list_bucket_tree
            >>> for file_info in list_bucket_tree(bucket_id="username/my-bucket"):
            ...     print(file_info.path)

            >>> # Filter by prefix
            >>> for file_info in list_bucket_tree(bucket_id="username/my-bucket", prefix="models/"):
            ...     print(file_info.path)
            ```
        """
        from ._buckets import BucketFile, BucketFolder

        encoded_prefix = "/" + quote(prefix, safe="") if prefix else ""
        params = {}
        if recursive is not None:
            params["recursive"] = recursive
        for item in paginate(
            path=f"{self.endpoint}/api/buckets/{bucket_id}/tree{encoded_prefix}",
            headers=self._build_hf_headers(token=token),
            params=params,
        ):
            if item["type"] == "file":
                yield BucketFile(**item)
            elif item["type"] == "directory":
                yield BucketFolder(**item)

    @validate_hf_hub_args
    def get_bucket_paths_info(
        self,
        bucket_id: str,
        paths: Iterable[str],
        *,
        token: str | bool | None = None,
    ) -> Iterable[BucketFile]:
        """
        Get information about a bucket's paths.

        Calls are made in batches of 1000 paths. Results are yielded as they are received.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            paths (`Iterable[str]`):
                The paths to get information about. If a path does not exist, it is ignored without raising an exception.
                Only file paths are supported.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            `Iterable[BucketFile]`:
                The information about the paths, as an iterable of [`BucketFile`] objects.

        Example:
        ```py
        >>> from huggingface_hub import get_bucket_paths_info
        >>> paths_info = get_bucket_paths_info("username/my-bucket", ["file.txt", "checkpoints/model.safetensors"])
        >>> for info in paths_info:
        ...     print(info)
        BucketFile(type='file', path='file.txt', size=2379, xet_hash='96e637d9665bd35477b1908a23f2e254edfba0618dbd2d62f90a6baee7d139cf', mtime=datetime.datetime(2024, 9, 25, 15, 31, 2, 346000, tzinfo=datetime.timezone.utc))
        BucketFile(type='file', path='checkpoints/model.safetensors', size=2408828, xet_hash='3ed0e9fefe788ddd61d1e26eba67057e9740a064b009256fbafadf6bb95785ca', mtime=datetime.datetime(2024, 9, 25, 15, 31, 2, 346000, tzinfo=datetime.timezone.utc))
        ```
        """
        from ._buckets import BucketFile

        headers = self._build_hf_headers(token=token)

        for batch in chunk_iterable(paths, chunk_size=_BUCKET_PATHS_INFO_BATCH_SIZE):
            response = http_backoff(
                "POST",
                f"{self.endpoint}/api/buckets/{bucket_id}/paths-info",
                json={"paths": list(batch)},
                headers=headers,
            )
            hf_raise_for_status(response)
            for path_info in response.json():
                yield BucketFile(**path_info)

    @validate_hf_hub_args
    def copy_files(self, source: str, destination: str, *, token: str | bool | None = None) -> None:
        """Copy files between locations on the Hub.

        Copy files from a bucket or repository (model, dataset, space) to a bucket or another repository.
        Both individual files and entire folders are supported.

        When copying folders, a trailing `/` on the source path uses rsync-style semantics: copy the *contents*
        of the folder into the destination, without nesting the source folder itself. Without a trailing `/`,
        the source folder is nested inside the destination (like `cp -r`).

        When copying from a repository to a bucket, `.gitattributes` files are automatically excluded since they
        are git-specific metadata and not relevant in a bucket context.

        Copies to a repository use [`CommitOperationCopy`] under the hood and create a commit on the destination
        repository. Files from a bucket or a Xet V2 repository can only be copied to a Xet V2 repository.

        > [!WARNING]
        > Server-side copies only work within the same [storage region](https://huggingface.co/docs/hub/storage-regions).

        Args:
            source (`str`):
                Source location as an `hf://` URI. Can be a bucket path (e.g. `"hf://buckets/username/my-bucket/path/to/file"`)
                or a repo path (e.g. `"hf://username/my-model/weights.bin"`, `"hf://datasets/username/my-dataset/data/"`).
            destination (`str`):
                Destination location as an `hf://` URI pointing to a bucket (e.g. `"hf://buckets/username/my-bucket/target/path"`)
                or a repository (e.g. `"hf://username/my-model/target/path"`).
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError):
                If source/destination URIs are invalid or if copying files from a bucket or a Xet V2 repository to a
                non-V2 repository.

        Example:
            ```python
            >>> from huggingface_hub import copy_files

            # Copy a single file between buckets
            >>> copy_files("hf://buckets/username/my-bucket/data.bin", "hf://buckets/username/other-bucket/data.bin")

            # Copy a folder into another bucket (nests: backup/models/...)
            >>> copy_files("hf://buckets/username/my-bucket/models", "hf://buckets/username/other-bucket/backup/")

            # Copy folder contents (trailing /): files go directly into backup/
            >>> copy_files("hf://buckets/username/my-bucket/models/", "hf://buckets/username/other-bucket/backup/")

            # Copy a file from a model repo to a bucket
            >>> copy_files("hf://username/my-model/model.safetensors", "hf://buckets/username/my-bucket/")

            # Copy an entire dataset to a bucket
            >>> copy_files("hf://datasets/username/my-dataset/", "hf://buckets/username/my-bucket/datasets/")

            # Copy files between repositories
            >>> copy_files("hf://username/source-model/", "hf://username/dest-model/")

            # Copy a file from one repo to another
            >>> copy_files("hf://username/source-model/config.json", "hf://username/dest-model/config.json")

            # Copy a folder from a bucket to a (Xet V2) repo
            >>> copy_files("hf://buckets/username/my-bucket/checkpoints/", "hf://username/my-model/")
            ```
        """
        source_uri = parse_hf_uri(source)
        destination_uri = parse_hf_uri(destination)

        # Rsync-style trailing slash on source: "copy contents of" instead of "copy directory into".
        # Check before parsing strips the slash.
        merge_contents = source.endswith("/")

        if destination_uri.is_repo:
            self._copy_to_repo(source_uri, destination_uri, merge_contents, source, destination, token=token)
        else:
            self._copy_to_bucket(source_uri, destination_uri, merge_contents, source, destination, token=token)

    def _copy_to_bucket(
        self,
        source: HfUri,
        destination: HfUri,
        merge_contents: bool,
        source_str: str,
        destination_str: str,
        *,
        token: str | bool | None = None,
    ) -> None:

        destination_bucket_id = destination.id
        destination_path = destination.path_in_repo
        destination_is_directory = False
        destination_exists_as_directory = False

        if destination_path == "":
            destination_is_directory = True
            destination_exists_as_directory = True
        else:
            dest_path_info = list(self.get_bucket_paths_info(destination_bucket_id, [destination_path], token=token))
            if dest_path_info:
                destination_is_directory = False
            else:
                # The server matches `prefix` lexically (listing "logs" also returns "logs.json" or "logs_backup/")
                # => only count entries that are `destination_path` itself or below it.
                destination_exists_as_directory = any(
                    item.path == destination_path or item.path.startswith(f"{destination_path}/")
                    for item in self.list_bucket_tree(
                        destination_bucket_id, prefix=destination_path, recursive=False, token=token
                    )
                )
                destination_is_directory = destination_exists_as_directory or destination_str.endswith("/")

        all_adds: list[tuple[str | Path | bytes, str]] = []
        all_copies: list[tuple[str, str, str, str]] = []
        pending_downloads: list[tuple[str, str]] = []

        def _add_repo_file(file: RepoFile, target_path: str) -> None:
            if file.xet_hash is not None:
                all_copies.append((source.type, source.id, file.xet_hash, target_path))
            else:
                pending_downloads.append((file.path, target_path))

        if source.is_bucket:
            for bucket_file, target_path in self._iter_bucket_files_for_copy(
                source,
                destination_path,
                destination_is_directory,
                destination_exists_as_directory,
                merge_contents,
                token=token,
            ):
                all_copies.append(("bucket", source.id, bucket_file.xet_hash, target_path))
        else:
            for file, target_path in self._iter_repo_files_for_copy(
                source,
                destination_path,
                destination_is_directory,
                destination_exists_as_directory,
                merge_contents,
                token=token,
            ):
                # Skip .gitattributes files (git-specific metadata, not relevant in a bucket)
                if file.path.rsplit("/", 1)[-1] == ".gitattributes":
                    continue
                _add_repo_file(file, target_path)

        if not all_copies and not all_adds and not pending_downloads:
            if source.is_bucket:
                raise EntryNotFoundError(f"No files found at '{source_str}' in bucket '{source.id}'.")
            else:
                raise EntryNotFoundError(f"No files found at '{source_str}' in {source.type} '{source.id}'.")

        if pending_downloads:
            from .utils import silent_tqdm

            def _download_and_collect(item: tuple[str, str]) -> None:
                file_path, target_path = item
                local_path = self.hf_hub_download(
                    repo_id=source.id,
                    repo_type=source.type,
                    filename=file_path,
                    revision=source.revision,
                    token=token,
                    tqdm_class=silent_tqdm,  # type: ignore
                )
                all_adds.append((local_path, target_path))

            from .utils import hf_thread_map

            hf_thread_map(_download_and_collect, pending_downloads, desc="Downloading text files for copy")

        self.batch_bucket_files(destination_bucket_id, add=all_adds, copy=all_copies, token=token)

    def _iter_bucket_files_for_copy(
        self,
        source: HfUri,
        destination_path: str,
        destination_is_directory: bool,
        destination_exists_as_directory: bool,
        merge_contents: bool,
        *,
        token: str | bool | None = None,
    ) -> Iterable[tuple["BucketFile", str]]:
        """Yield (file, target_path) pairs from a bucket source, with target paths resolved."""
        from ._buckets import BucketFile

        def _resolve(src_file_path: str, src_root_path: str | None, is_single_file: bool) -> str:
            return _resolve_copy_target_path(
                src_file_path,
                src_root_path,
                is_single_file,
                destination_path,
                destination_is_directory,
                destination_exists_as_directory,
                merge_contents,
            )

        source_path = source.path_in_repo
        source_path_info = list(self.get_bucket_paths_info(source.id, [source_path], token=token))
        if source_path_info:
            yield source_path_info[0], _resolve(source_path_info[0].path, None, is_single_file=True)
        else:
            for item in self.list_bucket_tree(source.id, prefix=source_path or None, recursive=True, token=token):
                if not isinstance(item, BucketFile):
                    continue
                if source_path and not (item.path == source_path or item.path.startswith(source_path + "/")):
                    continue
                yield item, _resolve(item.path, source_path or None, is_single_file=False)

    def _iter_repo_files_for_copy(
        self,
        source: HfUri,
        destination_path: str,
        destination_is_directory: bool,
        destination_exists_as_directory: bool,
        merge_contents: bool,
        *,
        token: str | bool | None = None,
    ) -> Iterable[tuple[RepoFile, str]]:
        """Yield (file, target_path) pairs from a repo source, with target paths resolved."""
        source_path = source.path_in_repo
        source_repo_path_info: list[RepoFile | RepoFolder] = []
        if source_path != "":
            source_repo_path_info = self.get_paths_info(
                repo_id=source.id,
                paths=[source_path],
                repo_type=source.type,
                revision=source.revision,
                token=token,
            )

        def _resolve(src_file_path: str, src_root_path: str | None, is_single_file: bool) -> str:
            return _resolve_copy_target_path(
                src_file_path,
                src_root_path,
                is_single_file,
                destination_path,
                destination_is_directory,
                destination_exists_as_directory,
                merge_contents,
            )

        if len(source_repo_path_info) == 1 and isinstance(source_repo_path_info[0], RepoFile):
            file = source_repo_path_info[0]
            yield file, _resolve(file.path, None, is_single_file=True)
        else:
            for repo_item in self.list_repo_tree(
                repo_id=source.id,
                path_in_repo=source_path,
                recursive=True,
                repo_type=source.type,
                revision=source.revision,
                token=token,
            ):
                if not isinstance(repo_item, RepoFile):
                    continue
                yield repo_item, _resolve(repo_item.path, source_path or None, is_single_file=False)

    def _copy_to_repo(
        self,
        source: HfUri,
        destination: HfUri,
        merge_contents: bool,
        source_str: str,
        destination_str: str,
        *,
        token: str | bool | None = None,
    ) -> None:

        from ._commit_api import CommitOperationCopy

        destination_path = destination.path_in_repo
        destination_is_directory = False
        destination_exists_as_directory = False

        if destination_path == "":
            destination_is_directory = True
            destination_exists_as_directory = True
        else:
            dest_path_info = self.get_paths_info(
                repo_id=destination.id,
                paths=[destination_path],
                repo_type=destination.type,
                revision=destination.revision,
                token=token,
            )
            if len(dest_path_info) == 1 and isinstance(dest_path_info[0], RepoFile):
                destination_is_directory = False
            elif len(dest_path_info) == 1 and isinstance(dest_path_info[0], RepoFolder):
                destination_is_directory = True
                destination_exists_as_directory = True
            else:
                try:
                    destination_exists_as_directory = any(
                        self.list_repo_tree(
                            repo_id=destination.id,
                            path_in_repo=destination_path,
                            repo_type=destination.type,
                            revision=destination.revision,
                            token=token,
                        )
                    )
                except RemoteEntryNotFoundError:
                    destination_exists_as_directory = False
                destination_is_directory = destination_exists_as_directory or destination_str.endswith("/")

        is_same_repo = source.id == destination.id and source.type == destination.type
        iter_files = self._iter_bucket_files_for_copy if source.is_bucket else self._iter_repo_files_for_copy

        commit_ops: list[CommitOperationCopy] = [
            CommitOperationCopy(
                src_path_in_repo=file.path,
                path_in_repo=target,
                src_revision=source.revision,
                src_repo_id=None if is_same_repo else source.id,
                src_repo_type=None if is_same_repo else source.type,
            )
            for file, target in iter_files(
                source,
                destination_path,
                destination_is_directory,
                destination_exists_as_directory,
                merge_contents,
                token=token,
            )
        ]

        if not commit_ops:
            raise EntryNotFoundError(f"No files found at '{source_str}' in {source.type} '{source.id}'.")

        self.create_commit(
            repo_id=destination.id,
            repo_type=destination.type,
            revision=destination.revision,
            operations=commit_ops,
            commit_message=f"Copy files from {source.type}s/{source.id}",
            token=token,
        )

    @validate_hf_hub_args
    def batch_bucket_files(
        self,
        bucket_id: str,
        *,
        add: list[tuple[str | Path | bytes, str]] | None = None,
        copy: list[tuple[str, str, str, str]] | None = None,
        delete: list[str] | None = None,
        token: str | bool | None = None,
    ):
        """Add, copy, and/or delete files in a bucket.

        This is a non-transactional operation. If an error occurs in the process, some files may have been uploaded,
        copied, or deleted while others haven't.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            add (`list` of `tuple`, *optional*):
                Files to upload. Each element is a `(source, destination)` tuple where `source` is a path to a local
                file (`str` or `Path`) or raw `bytes` content, and `destination` is the path in the bucket. When
                uploading a local file, its modification time and POSIX file mode (permission bits, except on
                Windows) are stored alongside it. Symlinks are followed and uploaded as regular files.
            copy (`list` of `tuple`, *optional*):
                Files to copy by xet hash. Each element is a `(source_repo_type, source_repo_id, xet_hash,
                destination)` tuple where:
                - `source_repo_type` is the type of the source repository: `"model"`, `"dataset"`, `"space"`, or
                  `"bucket"`.
                - `source_repo_id` is the ID of the source repository or bucket (e.g. `"username/my-model"`).
                - `xet_hash` is the xet hash of the file to copy.
                - `destination` is the destination path in the bucket.
                This is a server-side operation — no data is downloaded or re-uploaded.
            delete (`list` of `str`, *optional*):
                Paths of files to delete from the bucket.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Raises:
            [`~errors.BucketBatchError`]:
                If the server reports that some operations failed. The error is raised once every operation has
                been sent, so the other operations of the batch have been applied.

        Example:
            ```python
            >>> from huggingface_hub import batch_bucket_files

            # Upload files
            >>> batch_bucket_files(
            ...     "username/my-bucket",
            ...     add=[
            ...         ("./model.safetensors", "models/model.safetensors"),
            ...         (b'{{"key": "value"}}', "config.json"),
            ...     ],
            ... )

            # Copy xet files from another bucket or repo (server-side, no data transfer)
            >>> batch_bucket_files(
            ...     "username/my-bucket",
            ...     copy=[
            ...         ("bucket", "username/source-bucket", "<xethash_1>", "models/model.safetensors"),
            ...         ("model", "username/my-model", "<xethash_2>", "models/config.safetensors"),
            ...     ],
            ... )

            # Delete files
            >>> batch_bucket_files("username/my-bucket", delete=["old-model.bin"])

            # Upload and delete in one batch
            >>> batch_bucket_files(
            ...     "username/my-bucket",
            ...     add=[("./new.txt", "new.txt")],
            ...     delete=["old.txt"],
            ... )
            ```
        """
        add = add or []
        copy = copy or []
        delete = delete or []

        # Small batch: do everything in one call
        if len(add) + len(copy) + len(delete) <= _BUCKET_BATCH_ADD_CHUNK_SIZE:
            self._batch_bucket_files(bucket_id, add=add, copy=copy, delete=delete, token=token)  # type: ignore
            return

        # Large batch: chunk copies first (no upload), then adds, then deletes
        from .utils import are_progress_bars_disabled
        from .utils._xet_progress_reporting import XetUploadProgressReporter

        if add and not are_progress_bars_disabled():
            progress = XetUploadProgressReporter(total_files=len(add))
        else:
            progress = None

        # A failing chunk must not stop the others: collect the errors and raise once everything has been sent
        errors: list[BucketBatchError] = []

        def _send_chunk(**operations: Any) -> None:
            try:
                self._batch_bucket_files(bucket_id, token=token, **operations)
            except BucketBatchError as error:
                logger.warning(str(error))
                errors.append(error)

        try:
            for copy_chunk in chunk_iterable(copy, chunk_size=_BUCKET_BATCH_ADD_CHUNK_SIZE):
                _send_chunk(copy=list(copy_chunk))

            for add_chunk in chunk_iterable(add, chunk_size=_BUCKET_BATCH_ADD_CHUNK_SIZE):
                _send_chunk(add=list(add_chunk), _progress=progress)

            for delete_chunk in chunk_iterable(delete, chunk_size=_BUCKET_BATCH_DELETE_CHUNK_SIZE):
                _send_chunk(delete=list(delete_chunk))
        finally:
            if progress is not None:
                progress.close()

        if errors:
            raise _bucket_batch_error(
                bucket_id,
                [failure for error in errors for failure in error.failures],
                sent=len(add) + len(copy) + len(delete),
                response=errors[-1].response,
            )

    def _batch_bucket_files(
        self,
        bucket_id: str,
        *,
        add: list[tuple[str | Path | bytes, str] | _BucketAddFile] | None = None,
        copy: list[tuple[str, str, str, str] | _BucketCopyFile] | None = None,
        delete: list[str | _BucketDeleteFile] | None = None,
        token: str | bool | None = None,
        _progress: XetUploadProgressReporter | None = None,
    ):
        """Internal method: process a single batch of bucket file operations (upload to XET + call /batch)."""
        from ._buckets import _BucketAddFile, _BucketCopyFile, _BucketDeleteFile

        # Convert public API inputs to internal operation objects
        operations: list[_BucketAddFile | _BucketCopyFile | _BucketDeleteFile] = []
        if add:
            for add_item in add:
                if isinstance(add_item, _BucketAddFile):
                    operations.append(add_item)
                else:
                    source, destination = add_item
                    operations.append(_BucketAddFile(source=source, destination=destination))
        if copy:
            for copy_item in copy:
                if isinstance(copy_item, _BucketCopyFile):
                    operations.append(copy_item)
                else:
                    source_repo_type, source_repo_id, xet_hash, destination = copy_item
                    operations.append(
                        _BucketCopyFile(
                            destination=destination,
                            xet_hash=xet_hash,
                            source_repo_type=source_repo_type,
                            source_repo_id=source_repo_id,
                        )
                    )
        if delete:
            for delete_item in delete:
                if isinstance(delete_item, _BucketDeleteFile):
                    operations.append(delete_item)
                else:
                    operations.append(_BucketDeleteFile(path=delete_item))

        if not operations:
            return

        from hf_xet import SKIP_SHA256

        from .utils import are_progress_bars_disabled
        from .utils._xet import (
            XetTokenType,
            abort_xet_session,
            get_xet_session,
            xet_connection_info_refresh_url,
            xet_headers_without_auth,
        )
        from .utils._xet_progress_reporting import XetUploadProgressReporter

        headers = self._build_hf_headers(token=token)

        add_operations = [op for op in operations if isinstance(op, _BucketAddFile)]
        add_operations_to_upload = [op for op in add_operations if op.xet_hash is None]
        add_bytes_operations = [op for op in add_operations if isinstance(op.source, bytes)]
        add_path_operations = [op for op in add_operations if not isinstance(op.source, bytes)]

        if len(add_operations_to_upload) > 0:
            refresh_url = xet_connection_info_refresh_url(
                token_type=XetTokenType.WRITE,
                repo_id=bucket_id,
                repo_type="bucket",
                endpoint=self.endpoint,
            )
            xet_headers = xet_headers_without_auth(headers)

            owns_progress = _progress is None
            if _progress is not None:
                progress = _progress
                progress.reset_for_next_commit()
                progress_callback = progress.update_progress
            elif not are_progress_bars_disabled():
                progress = XetUploadProgressReporter()
                progress_callback = progress.update_progress
            else:
                progress, progress_callback = None, None

            session = get_xet_session()

            try:
                with session.new_upload_commit(
                    token_refresh_url=refresh_url,
                    token_refresh_headers=headers,
                    custom_headers=xet_headers,
                    progress_callback=progress_callback,
                ) as commit:
                    handles = []
                    for op in add_path_operations:
                        if op.xet_hash is None:
                            handles.append((commit.start_upload_file(str(op.source), sha256=SKIP_SHA256), op))
                    for op in add_bytes_operations:
                        if op.xet_hash is None:
                            handles.append((commit.start_upload_bytes(op.source, sha256=SKIP_SHA256), op))
                for handle, op in handles:
                    result = handle.result()
                    op.xet_hash = result.xet_info.hash
                    op.size = result.xet_info.file_size
            except KeyboardInterrupt:
                abort_xet_session()
                raise
            finally:
                if owns_progress and progress is not None:
                    progress.close()

        def _payload_as_ndjson() -> Iterable[bytes]:
            for op in operations:
                if isinstance(op, _BucketAddFile):
                    payload = {
                        "type": "addFile",
                        "path": op.destination,
                        "xetHash": op.xet_hash,
                        "mtime": op.mtime,
                    }
                    if op.content_type is not None:
                        payload["contentType"] = op.content_type
                    if op.mode is not None:
                        payload["mode"] = op.mode
                elif isinstance(op, _BucketCopyFile):
                    payload = {
                        "type": "copyFile",
                        "path": op.destination,
                        "xetHash": op.xet_hash,
                        "mtime": op.mtime,
                        "sourceRepoType": op.source_repo_type,
                        "sourceRepoId": op.source_repo_id,
                    }
                else:
                    payload = {
                        "type": "deleteFile",
                        "path": op.path,
                    }
                yield json.dumps(payload).encode()
                yield b"\n"

        headers = {
            "Content-Type": "application/x-ndjson",
            **headers,
        }
        data = b"".join(_payload_as_ndjson())

        # Also retry 409: the Hub answers it when an internal operation (e.g. directory rebuild) holds the bucket.
        response = http_backoff(
            "POST",
            f"{self.endpoint}/api/buckets/{bucket_id}/batch",
            headers=headers,
            content=data,
            retry_on_status_codes=(*_DEFAULT_RETRY_ON_STATUS_CODES, 409),
        )
        # Failed operations are listed in the body of a 200 (partial failure) or a 422 (all failed)
        if response.status_code in (200, 422):
            failures = response.json().get("failed", [])
            if failures:
                raise _bucket_batch_error(bucket_id, failures, sent=len(operations), response=response)
        hf_raise_for_status(response)

    @validate_hf_hub_args
    def get_bucket_file_metadata(
        self,
        bucket_id: str,
        remote_path: str,
        *,
        token: str | bool | None = None,
    ) -> BucketFileMetadata:
        """Fetch metadata of a file in a bucket.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            remote_path (`str`):
                The path of the file in the bucket.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Returns:
            [`BucketFileMetadata`]: The file metadata containing size, xet information and POSIX file mode (if set).

        Example:
            ```python
            >>> from huggingface_hub import get_bucket_file_metadata
            >>> metadata = get_bucket_file_metadata(
            ...     bucket_id="username/my-bucket",
            ...     remote_path="models/model.safetensors",
            ... )
            >>> metadata.size
            42000
            ```
        """
        from ._buckets import BucketFileMetadata

        headers = self._build_hf_headers(token=token)
        headers["Accept-Encoding"] = "identity"  # prevent compression so the size matches the file

        response = _httpx2_follow_hub_redirects_with_backoff(
            "HEAD",
            f"{self.endpoint}/buckets/{bucket_id}/resolve/{quote(remote_path, safe='')}",
            headers=headers,
            retry_on_errors=True,
        )

        xet_file_data = parse_xet_file_data_from_response(response)
        if xet_file_data is None:
            raise ValueError(f"Could not parse xet file data for '{remote_path}' in bucket '{bucket_id}'.")

        size = response.headers.get(constants.HUGGINGFACE_HEADER_X_LINKED_SIZE) or (
            None if response.is_redirect else response.headers.get("Content-Length")
        )
        if size is None:
            raise ValueError(f"Could not get size for '{remote_path}' in bucket '{bucket_id}'.")

        mode = response.headers.get(constants.HUGGINGFACE_HEADER_X_FILE_MODE)
        return BucketFileMetadata(
            size=int(size), xet_file_data=xet_file_data, mode=int(mode) if mode is not None else None
        )

    @validate_hf_hub_args
    def download_bucket_files(
        self,
        bucket_id: str,
        files: list[tuple[str | BucketFile, str | Path]],
        *,
        raise_on_missing_files: bool = False,
        token: str | bool | None = None,
    ) -> None:
        """Download files from a bucket.

        Files input is a list of `(remote file, local file)` tuples where `remote file` is either the path of the file
        in the bucket or a [`BucketFile`] object, and `local file` is the destination path on the local filesystem.
        When passing a [`BucketFile`] object (obtained from [`list_bucket_tree`]), the method will skip the metadata
        fetching step and directly download the files.

        If a remote file is executable, the downloaded file is made executable too. If it is not, the executable bit is
        removed from the local file. This is not done on Windows. Other permission bits are not restored.

        Args:
            bucket_id (`str`):
                The ID of the bucket (e.g. `"username/my-bucket"`).
            files (`list[tuple[Union[str, BucketFile], Union[str, Path]]]`):
                Files to download as a list of tuple (source, destination). See description above for format details.
            raise_on_missing_files (`bool`, *optional*):
                If `True`, raise an [`EntryNotFoundError`] when a requested file does not exist in the bucket. If
                `False` (default), missing files are skipped with a warning.
            token (`bool` or `str`, *optional*):
                A valid user access token (string). Defaults to the locally saved
                token, which is the recommended method for authentication (see
                https://huggingface.co/docs/huggingface_hub/quick-start#authentication).
                To disable authentication, pass `False`.

        Example:
            ```python
            >>> from huggingface_hub import download_bucket_files

            >>> download_bucket_files(
            ...     bucket_id="username/my-bucket",
            ...     files=[
            ...         ("models/model.safetensors", "./local/model.safetensors"),
            ...         ("config.json", "./local/config.json"),
            ...     ],
            ... )
            ```

            ```python
            >>> from huggingface_hub import download_bucket_files, list_bucket_tree

            >>> parquet_files = [file for file in list_bucket_tree(bucket_id="username/my-bucket") if file.path.endswith(".parquet")]
            >>> download_bucket_files(
            ...     bucket_id="username/my-bucket",
            ...     files=[(file, f"./local/{file.path}") for file in parquet_files],
            ... )
            ```
        """
        from hf_xet import XetFileInfo  # type: ignore[no-redef]

        from ._buckets import BucketFile, _apply_executable_bit
        from .utils._xet import abort_xet_session, get_xet_session, xet_headers_without_auth

        headers = self._build_hf_headers(token=token)

        if len(files) == 0:
            return

        # Resolve all string paths to BucketFile objects in a single batch request
        str_paths = [path for path, _ in files if not isinstance(path, BucketFile)]
        bucket_files_by_path: dict[str, BucketFile] = {}
        if str_paths:
            bucket_files_by_path = {
                info.path: info for info in self.get_bucket_paths_info(bucket_id, str_paths, token=token)
            }

            # Check for missing files
            missing_paths = [path for path in str_paths if path not in bucket_files_by_path]
            if missing_paths:
                if raise_on_missing_files:
                    raise EntryNotFoundError(
                        f"{len(missing_paths)} file(s) not found in bucket '{bucket_id}': {', '.join(missing_paths)}"
                    )
                for path in missing_paths:
                    warnings.warn(f"File '{path}' not found in bucket '{bucket_id}'. Skipping.")

        non_zero_download_items: list[tuple[XetFileInfo, str]] = []
        downloaded_files: list[tuple[Path, int | None]] = []  # (local path, remote mode)
        first_valid_bucket_file: BucketFile | None = None
        for remote_file, local_path in files:
            if not isinstance(remote_file, BucketFile):
                if remote_file not in bucket_files_by_path:
                    continue  # skip missing files (already warned above)
                remote_file = bucket_files_by_path[remote_file]
            if first_valid_bucket_file is None:
                first_valid_bucket_file = remote_file
            dest_path = Path(local_path).absolute()
            if remote_file.size == 0:
                # Create empty file without downloading
                if dest_path.exists():
                    if dest_path.is_dir():
                        raise IsADirectoryError(f"Expected file but found directory at '{dest_path}'")
                    if dest_path.stat().st_size != 0:
                        dest_path.write_bytes(b"")
                else:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.touch()
                _apply_executable_bit(dest_path, remote_file.mode)
            else:
                non_zero_download_items.append((XetFileInfo(remote_file.xet_hash, remote_file.size), str(dest_path)))
                downloaded_files.append((dest_path, remote_file.mode))

        if len(non_zero_download_items) == 0 or first_valid_bucket_file is None:
            return

        # Fetch refresh route (same for all files in this bucket)
        remote_path = first_valid_bucket_file.path
        metadata = self.get_bucket_file_metadata(bucket_id, remote_path, token=token)

        xet_headers = xet_headers_without_auth(headers)

        # Download files
        from .utils._xet_progress_reporting import XetDownloadProgressReporter

        session = get_xet_session()

        with XetDownloadProgressReporter(
            reconstruction_desc="Downloading bucket files",
            transfer_desc="Downloading bytes",
            total=sum(xet_info.file_size for xet_info, _ in non_zero_download_items),
            log_level=logger.getEffectiveLevel(),
            name="huggingface_hub.download_bucket_files",
        ) as progress:
            try:
                with session.new_file_download_group(
                    token_refresh_url=metadata.xet_file_data.refresh_route,
                    token_refresh_headers=headers,
                    custom_headers=xet_headers,
                    progress_callback=progress.update_progress,
                ) as group:
                    for xet_info, dest in non_zero_download_items:
                        group.start_download_file(xet_info, dest)
            except KeyboardInterrupt:
                abort_xet_session()
                raise

        for dest_path, remote_mode in downloaded_files:
            _apply_executable_bit(dest_path, remote_mode)

    @validate_hf_hub_args
    def sync_bucket(
        self,
        source: str | None = None,
        dest: str | None = None,
        *,
        delete: bool = False,
        ignore_times: bool = False,
        ignore_sizes: bool = False,
        existing: bool = False,
        ignore_existing: bool = False,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        filter_from: str | None = None,
        plan: str | None = None,
        apply: str | None = None,
        dry_run: bool = False,
        verbose: bool = False,
        quiet: bool = False,
        token: bool | str | None = None,
    ) -> SyncPlan:
        """Sync files between a local directory and a bucket.

        This is equivalent to the ``hf buckets sync`` CLI command. One of ``source`` or ``dest`` must be a bucket path
        (``hf://buckets/...``) and the other must be a local directory path.

        Args:
            source (`str`, *optional*):
                Source path: local directory or ``hf://buckets/namespace/bucket_name(/prefix)``.
                Required unless using ``apply``.
            dest (`str`, *optional*):
                Destination path: local directory or ``hf://buckets/namespace/bucket_name(/prefix)``.
                Required unless using ``apply``.
            delete (`bool`, *optional*, defaults to `False`):
                Delete destination files not present in source.
            ignore_times (`bool`, *optional*, defaults to `False`):
                Skip files only based on size, ignoring modification times.
            ignore_sizes (`bool`, *optional*, defaults to `False`):
                Skip files only based on modification times, ignoring sizes.
            existing (`bool`, *optional*, defaults to `False`):
                Skip creating new files on receiver (only update existing files).
            ignore_existing (`bool`, *optional*, defaults to `False`):
                Skip updating files that exist on receiver (only create new files).
            include (`list[str]`, *optional*):
                Include files matching patterns (fnmatch-style).
            exclude (`list[str]`, *optional*):
                Exclude files matching patterns (fnmatch-style).
            filter_from (`str`, *optional*):
                Path to a filter file with include/exclude rules.
            plan (`str`, *optional*):
                Save sync plan to this JSONL file instead of executing.
            apply (`str`, *optional*):
                Apply a previously saved plan file. When set, ``source`` and ``dest`` are not needed.
            dry_run (`bool`, *optional*, defaults to `False`):
                Print sync plan to stdout as JSONL without executing.
            verbose (`bool`, *optional*, defaults to `False`):
                Show detailed per-file operations.
            quiet (`bool`, *optional*, defaults to `False`):
                Suppress all output and progress bars.
            token (Union[bool, str, None], optional):
                A valid user access token. If not provided, the locally saved token will be used.

        Returns:
            [`SyncPlan`]: The computed (or loaded) sync plan.

        Example:
            ```python
            >>> from huggingface_hub import HfApi
            >>> api = HfApi()

            # Upload local directory to bucket
            >>> api.sync_bucket("./data", "hf://buckets/username/my-bucket")

            # Download bucket to local directory
            >>> api.sync_bucket("hf://buckets/username/my-bucket", "./data")

            # Sync with delete and filtering
            >>> api.sync_bucket(
            ...     "./data",
            ...     "hf://buckets/username/my-bucket",
            ...     delete=True,
            ...     include=["*.safetensors"],
            ... )

            # Dry run: preview what would be synced
            >>> plan = api.sync_bucket("./data", "hf://buckets/username/my-bucket", dry_run=True)
            >>> plan.summary()
            {'uploads': 3, 'downloads': 0, 'deletes': 0, 'skips': 1, 'total_size': 4096}

            # Save plan for review, then apply
            >>> api.sync_bucket("./data", "hf://buckets/username/my-bucket", plan="sync-plan.jsonl")
            >>> api.sync_bucket(apply="sync-plan.jsonl")
            ```
        """
        from ._buckets import sync_bucket_internal

        return sync_bucket_internal(
            source=source,
            dest=dest,
            api=self,
            delete=delete,
            ignore_times=ignore_times,
            ignore_sizes=ignore_sizes,
            existing=existing,
            ignore_existing=ignore_existing,
            include=include,
            exclude=exclude,
            filter_from=filter_from,
            plan=plan,
            apply=apply,
            dry_run=dry_run,
            verbose=verbose,
            quiet=quiet,
            token=token,
        )


def _bucket_batch_error(
    bucket_id: str, failures: list[dict[str, str]], *, sent: int, response: httpx2.Response
) -> BucketBatchError:
    messages = [f"  - {f['path']}: {f['error']}" for f in failures[:_BUCKET_BATCH_MAX_LISTED_FAILURES]]
    if len(failures) > _BUCKET_BATCH_MAX_LISTED_FAILURES:
        messages.append(f"  - ... and {len(failures) - _BUCKET_BATCH_MAX_LISTED_FAILURES} more")
    error = BucketBatchError(
        f"Failed to apply {len(failures)} out of {sent} operation(s) on bucket '{bucket_id}':\n" + "\n".join(messages),
        response=response,
    )
    error.failures = failures
    return error


def _parse_revision_from_pr_url(pr_url: str) -> str:
    """Safely parse revision number from a PR url.

    Example:
    ```py
    >>> _parse_revision_from_pr_url("https://huggingface.co/bigscience/bloom/discussions/2")
    "refs/pr/2"
    ```
    """
    re_match = _REGEX_DISCUSSION_URL.fullmatch(pr_url)
    if re_match is None:
        raise RuntimeError(f"Unexpected response from the hub, expected a Pull Request URL but got: '{pr_url}'")
    return f"refs/pr/{re_match[1]}"


def parse_local_safetensors_file_metadata(path: str | Path) -> SafetensorsFileMetadata:
    """
    Parse metadata from a local safetensors file.

    For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

    Args:
        path (`str` or `Path`):
            Path to the safetensors file.

    Returns:
        [`SafetensorsFileMetadata`]: information related to the safetensors file.

    Raises:
        [`SafetensorsParsingError`]:
            If the safetensors file header couldn't be parsed correctly.
        `FileNotFoundError`:
            If the file does not exist.

    Example:
        ```py
        >>> metadata = parse_local_safetensors_file_metadata("path/to/model.safetensors")
        >>> metadata
        SafetensorsFileMetadata(
            metadata={'format': 'pt'},
            tensors={'layer.weight': TensorInfo(dtype='F32', shape=[512, 512], ...}, ...}
        )
        >>> metadata.parameter_count
        {'F32': 262144}
        ```
    """
    path = Path(path)
    filename = path.name
    context_msg = f"path '{path}'"

    with open(path, "rb") as f:
        # 1. Read first 8 bytes and parse/validate metadata size using shared helper
        size_bytes = f.read(8)
        metadata_size = _get_safetensors_metadata_size(size_bytes, filename, context_msg)

        # 2. Read metadata bytes
        metadata_as_bytes = f.read(metadata_size)
        if len(metadata_as_bytes) < metadata_size:
            raise SafetensorsParsingError(
                f"Failed to parse safetensors header for '{filename}' ({context_msg}): file is truncated. Expected "
                f"{metadata_size} bytes of metadata but got {len(metadata_as_bytes)}."
            )

    # 3. Parse using shared helper
    return _parse_safetensors_header(metadata_as_bytes, filename, context_msg)


def get_local_safetensors_metadata(path: str | Path) -> SafetensorsRepoMetadata:
    """
    Parse metadata for a local safetensors file or folder.

    Supports:
    - Single safetensors file (e.g., `model.safetensors`)
    - Directory with non-sharded model (contains `model.safetensors`)
    - Directory with sharded model (contains `model.safetensors.index.json`)

    For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

    Args:
        path (`str` or `Path`):
            Path to a safetensors file or directory containing safetensors files.

    Returns:
        [`SafetensorsRepoMetadata`]: information related to the safetensors repo.

    Raises:
        [`NotASafetensorsRepoError`]:
            If the path is not a valid safetensors file or folder (i.e., doesn't have either a
            `model.safetensors` or a `model.safetensors.index.json` file).
        [`SafetensorsParsingError`]:
            If a safetensors file header couldn't be parsed correctly.
        `FileNotFoundError`:
            If the path does not exist.

    Example:
        ```py
        # Parse single safetensors file
        >>> metadata = get_local_safetensors_metadata("path/to/model.safetensors")
        >>> metadata
        SafetensorsRepoMetadata(metadata=None, sharded=False, weight_map={...}, files_metadata={...})

        # Parse directory with sharded model
        >>> metadata = get_local_safetensors_metadata("path/to/model_folder")
        >>> metadata
        SafetensorsRepoMetadata(metadata={'total_size': ...}, sharded=True, weight_map={...}, files_metadata={...})
        >>> len(metadata.files_metadata)
        3  # Number of safetensors shards
        ```
    """
    path = Path(path)

    # Case 1: Direct path to a safetensors file
    if path.is_file():
        file_metadata = parse_local_safetensors_file_metadata(path)
        return SafetensorsRepoMetadata(
            metadata=None,
            sharded=False,
            weight_map={tensor_name: path.name for tensor_name in file_metadata.tensors.keys()},
            files_metadata={path.name: file_metadata},
        )

    # Case 2: Directory
    if not path.is_dir():
        raise FileNotFoundError(f"Path '{path}' does not exist.")

    single_file_path = path / constants.SAFETENSORS_SINGLE_FILE
    index_file_path = path / constants.SAFETENSORS_INDEX_FILE

    # Case 2a: Non-sharded model (single model.safetensors file)
    if single_file_path.exists():
        file_metadata = parse_local_safetensors_file_metadata(single_file_path)
        return SafetensorsRepoMetadata(
            metadata=None,
            sharded=False,
            weight_map={
                tensor_name: constants.SAFETENSORS_SINGLE_FILE for tensor_name in file_metadata.tensors.keys()
            },
            files_metadata={constants.SAFETENSORS_SINGLE_FILE: file_metadata},
        )

    # Case 2b: Sharded model (model.safetensors.index.json)
    if index_file_path.exists():
        with open(index_file_path) as f:
            index = json.load(f)

        weight_map = index.get("weight_map", {})

        # Parse metadata from each shard
        files_metadata = {}
        for shard_filename in set(weight_map.values()):
            shard_path = path / shard_filename
            files_metadata[shard_filename] = parse_local_safetensors_file_metadata(shard_path)

        return SafetensorsRepoMetadata(
            metadata=index.get("metadata", None),
            sharded=True,
            weight_map=weight_map,
            files_metadata=files_metadata,
        )

    # Not a valid safetensors folder
    raise NotASafetensorsRepoError(
        f"'{path}' is not a valid safetensors folder. Couldn't find '{constants.SAFETENSORS_INDEX_FILE}' or "
        f"'{constants.SAFETENSORS_SINGLE_FILE}' files."
    )


api = HfApi()

whoami = api.whoami
auth_check = api.auth_check

list_models = api.list_models
model_info = api.model_info

list_datasets = api.list_datasets
list_dataset_parquet_files = api.list_dataset_parquet_files
dataset_info = api.dataset_info
get_dataset_leaderboard = api.get_dataset_leaderboard

list_spaces = api.list_spaces
list_space_templates = api.list_space_templates
search_spaces = api.search_spaces
space_info = api.space_info

kernel_info = api.kernel_info

list_papers = api.list_papers
paper_info = api.paper_info
read_paper = api.read_paper
list_daily_papers = api.list_daily_papers
submit_paper = api.submit_paper

repo_exists = api.repo_exists
revision_exists = api.revision_exists
file_exists = api.file_exists
repo_info = api.repo_info
resolve_revision = api.resolve_revision
list_repo_files = api.list_repo_files
list_repo_refs = api.list_repo_refs
list_repo_commits = api.list_repo_commits
list_repo_tree = api.list_repo_tree
get_paths_info = api.get_paths_info
verify_repo_checksums = api.verify_repo_checksums

get_model_tags = api.get_model_tags
get_dataset_tags = api.get_dataset_tags

create_commit = api.create_commit
create_repo = api.create_repo
delete_repo = api.delete_repo
update_repo_settings = api.update_repo_settings
assign_resource_group_item = api.assign_resource_group_item
unassign_resource_group_item = api.unassign_resource_group_item
move_repo = api.move_repo
upload_file = api.upload_file
upload_folder = api.upload_folder
delete_file = api.delete_file
delete_folder = api.delete_folder
delete_files = api.delete_files
preupload_lfs_files = api.preupload_lfs_files
create_branch = api.create_branch
delete_branch = api.delete_branch
create_tag = api.create_tag
delete_tag = api.delete_tag
get_full_repo_name = api.get_full_repo_name

# Danger-zone API
super_squash_history = api.super_squash_history
list_lfs_files = api.list_lfs_files
permanently_delete_lfs_files = api.permanently_delete_lfs_files

# Safetensors helpers
get_safetensors_metadata = api.get_safetensors_metadata
get_sharded_safetensors_metadata = api.get_sharded_safetensors_metadata
parse_safetensors_file_metadata = api.parse_safetensors_file_metadata

# Background jobs
run_as_future = api.run_as_future

# Activity API
list_liked_repos = api.list_liked_repos
list_repo_likers = api.list_repo_likers
list_user_repos = api.list_user_repos
unlike = api.unlike

# Community API
get_discussion_details = api.get_discussion_details
get_repo_discussions = api.get_repo_discussions
create_discussion = api.create_discussion
create_pull_request = api.create_pull_request
change_discussion_status = api.change_discussion_status
comment_discussion = api.comment_discussion
edit_discussion_comment = api.edit_discussion_comment
rename_discussion = api.rename_discussion
merge_pull_request = api.merge_pull_request
upload_attachment = api.upload_attachment

# Space API
get_space_secrets = api.get_space_secrets
add_space_secret = api.add_space_secret
delete_space_secret = api.delete_space_secret
get_space_variables = api.get_space_variables
add_space_variable = api.add_space_variable
delete_space_variable = api.delete_space_variable
get_space_runtime = api.get_space_runtime
list_spaces_hardware = api.list_spaces_hardware
get_zero_gpu_quota = api.get_zero_gpu_quota
request_space_hardware = api.request_space_hardware
set_space_sleep_time = api.set_space_sleep_time
pause_space = api.pause_space
restart_space = api.restart_space
duplicate_repo = api.duplicate_repo
set_space_volumes = api.set_space_volumes
delete_space_volumes = api.delete_space_volumes
enable_space_dev_mode = api.enable_space_dev_mode
disable_space_dev_mode = api.disable_space_dev_mode
fetch_space_logs = api.fetch_space_logs
wait_for_space = api.wait_for_space

# Inference Endpoint API
list_inference_endpoints = api.list_inference_endpoints
create_inference_endpoint = api.create_inference_endpoint
get_inference_endpoint = api.get_inference_endpoint
update_inference_endpoint = api.update_inference_endpoint
delete_inference_endpoint = api.delete_inference_endpoint
pause_inference_endpoint = api.pause_inference_endpoint
resume_inference_endpoint = api.resume_inference_endpoint
scale_to_zero_inference_endpoint = api.scale_to_zero_inference_endpoint
create_inference_endpoint_from_catalog = api.create_inference_endpoint_from_catalog
list_inference_catalog = api.list_inference_catalog
list_inference_endpoints_hardware = api.list_inference_endpoints_hardware

# Collections API
get_collection = api.get_collection
list_collections = api.list_collections
create_collection = api.create_collection
update_collection_metadata = api.update_collection_metadata
update_collection_resource_group = api.update_collection_resource_group
delete_collection = api.delete_collection
add_collection_item = api.add_collection_item
update_collection_item = api.update_collection_item
delete_collection_item = api.delete_collection_item
delete_collection_item = api.delete_collection_item

# Access requests API
list_pending_access_requests = api.list_pending_access_requests
list_accepted_access_requests = api.list_accepted_access_requests
list_rejected_access_requests = api.list_rejected_access_requests
cancel_access_request = api.cancel_access_request
accept_access_request = api.accept_access_request
reject_access_request = api.reject_access_request
grant_access = api.grant_access

# Webhooks API
create_webhook = api.create_webhook
disable_webhook = api.disable_webhook
delete_webhook = api.delete_webhook
enable_webhook = api.enable_webhook
get_webhook = api.get_webhook
list_webhooks = api.list_webhooks
update_webhook = api.update_webhook


# User API
get_user_overview = api.get_user_overview
get_organization_overview = api.get_organization_overview
list_resource_groups = api.list_resource_groups
get_resource_group = api.get_resource_group
create_resource_group = api.create_resource_group
update_resource_group = api.update_resource_group
delete_resource_group = api.delete_resource_group
list_organization_followers = api.list_organization_followers
list_organization_members = api.list_organization_members
list_user_followers = api.list_user_followers
list_user_following = api.list_user_following

# Jobs API
run_job = api.run_job
fetch_job_logs = api.fetch_job_logs
fetch_job_metrics = api.fetch_job_metrics
list_jobs = api.list_jobs
list_jobs_hardware = api.list_jobs_hardware
inspect_job = api.inspect_job
wait_for_job = api.wait_for_job
rerun_job = api.rerun_job
cancel_job = api.cancel_job
update_job_labels = api.update_job_labels
update_job_expose = api.update_job_expose
run_uv_job = api.run_uv_job
create_scheduled_job = api.create_scheduled_job
list_scheduled_jobs = api.list_scheduled_jobs
inspect_scheduled_job = api.inspect_scheduled_job
delete_scheduled_job = api.delete_scheduled_job
suspend_scheduled_job = api.suspend_scheduled_job
resume_scheduled_job = api.resume_scheduled_job
trigger_scheduled_job = api.trigger_scheduled_job
update_scheduled_job_schedule = api.update_scheduled_job_schedule
update_scheduled_job_labels = api.update_scheduled_job_labels
create_scheduled_uv_job = api.create_scheduled_uv_job
sync_job_volume = api.sync_job_volume

# Buckets API
create_bucket = api.create_bucket
bucket_info = api.bucket_info
list_buckets = api.list_buckets
delete_bucket = api.delete_bucket
move_bucket = api.move_bucket
update_bucket_settings = api.update_bucket_settings
list_bucket_tree = api.list_bucket_tree
get_bucket_paths_info = api.get_bucket_paths_info
copy_files = api.copy_files
batch_bucket_files = api.batch_bucket_files
get_bucket_file_metadata = api.get_bucket_file_metadata
download_bucket_files = api.download_bucket_files
sync_bucket = api.sync_bucket

# Billing API
get_credits = api.get_credits
create_credits_purchase_link = api.create_credits_purchase_link
