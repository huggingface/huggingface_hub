import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Optional

from huggingface_hub.errors import InferenceEndpointError, InferenceEndpointTimeoutError

from .utils import get_session, logging, parse_datetime
from .utils._headers import get_token_to_send


if TYPE_CHECKING:
    from .hf_api import HfApi
    from .inference._client import InferenceClient
    from .inference._generated._async_client import AsyncInferenceClient

logger = logging.get_logger(__name__)


def _build_endpoint_image_payload(
    custom_image: dict,
    *,
    container_registry_username: str | None = None,
    container_registry_password: str | None = None,
) -> dict:
    """Build the `model.image` payload of an Inference Endpoint from a user-provided image dict.

    `model.image` is a union keyed by variant (`{"vLLM": {...}}`, `{"custom": {...}}`, ...). Only a flat
    container dict has a top-level `url` (required server-side, and no variant is named `url`), so dicts with
    one are wrapped in `{"custom": ...}`. Everything else is forwarded as-is, so variants added to the API
    later work without a release.
    """
    image = {"custom": custom_image} if "url" in custom_image else custom_image

    if container_registry_password is not None and container_registry_username is None:
        raise ValueError("`container_registry_password` requires `container_registry_username`.")
    if container_registry_username is None:
        return image

    custom_container = image.get("custom")
    if not isinstance(custom_container, dict):
        raise ValueError("Container registry credentials can only be set for a custom container image.")

    credentials = {"username": container_registry_username}
    if container_registry_password is not None:
        credentials["password"] = container_registry_password
    return {**image, "custom": {**custom_container, "credentials": credentials}}


# Image variants that declare `tensorParallelSize` / `dataParallelSize`. The API ignores a field a variant doesn't
# declare instead of rejecting it, so these only drive a warning: a wrong engine gets a visible no-op rather than a
# silent one, and an engine the API adds later still works without a `huggingface_hub` release.
_TENSOR_PARALLEL_IMAGE_KEYS = ("sGLang", "vLLM")
_DATA_PARALLEL_IMAGE_KEYS = ("vLLM",)


def _set_parallelism_in_image(
    image: dict,
    *,
    tensor_parallel_size: int | None = None,
    data_parallel_size: int | None = None,
) -> dict:
    """Write the parallelism sizes into a `model.image` payload.

    They are engine settings, so they live inside the engine config (`{"vLLM": {"url": ..., "tensorParallelSize": 8}}`)
    rather than at the top level. Returns a new image dict, the input is left untouched.
    """
    image_key = next(iter(image), None)
    if image_key is None:
        raise ValueError("Cannot set the parallelism sizes: the image payload is empty.")

    for value, name, supported in (
        (tensor_parallel_size, "tensor_parallel_size", _TENSOR_PARALLEL_IMAGE_KEYS),
        (data_parallel_size, "data_parallel_size", _DATA_PARALLEL_IMAGE_KEYS),
    ):
        if value is not None and image_key not in supported:
            warnings.warn(
                f"`{name}` is not a known setting of the '{image_key}' image: the API will silently drop it."
                f" Engines that support it: {', '.join(supported)}.",
                UserWarning,
            )

    image = {image_key: {**image[image_key]}}
    if tensor_parallel_size is not None:
        image[image_key]["tensorParallelSize"] = tensor_parallel_size
    if data_parallel_size is not None:
        image[image_key]["dataParallelSize"] = data_parallel_size
    return image


class InferenceEndpointStatus(str, Enum):
    PENDING = "pending"
    INITIALIZING = "initializing"
    UPDATING = "updating"
    UPDATE_FAILED = "updateFailed"
    RUNNING = "running"
    PAUSED = "paused"
    FAILED = "failed"
    SCALED_TO_ZERO = "scaledToZero"


class InferenceEndpointType(str, Enum):
    PUBlIC = "public"
    AUTHENTICATED = "authenticated"
    PRIVATE = "private"


class InferenceEndpointScalingMetric(str, Enum):
    PENDING_REQUESTS = "pendingRequests"
    HARDWARE_USAGE = "hardwareUsage"


@dataclass
class InferenceEndpoint:
    """
    Contains information about a deployed Inference Endpoint.

    Args:
        name (`str`):
            The unique name of the Inference Endpoint.
        namespace (`str`):
            The namespace where the Inference Endpoint is located.
        repository (`str`):
            The name of the model repository deployed on this Inference Endpoint.
        status ([`InferenceEndpointStatus`]):
            The current status of the Inference Endpoint.
        url (`str`, *optional*):
            The URL of the Inference Endpoint, if available. Only a deployed Inference Endpoint will have a URL.
        framework (`str`):
            The machine learning framework used for the model.
        revision (`str`):
            The specific model revision deployed on the Inference Endpoint.
        task (`str`):
            The task associated with the deployed model.
        created_at (`datetime.datetime`):
            The timestamp when the Inference Endpoint was created.
        updated_at (`datetime.datetime`):
            The timestamp of the last update of the Inference Endpoint.
        type ([`InferenceEndpointType`]):
            The type of the Inference Endpoint (public, authenticated, private).
        raw (`dict`):
            The raw dictionary data returned from the API.
        token (`str` or `bool`, *optional*):
            Authentication token for the Inference Endpoint, if set when requesting the API. Will default to the
            locally saved token if not provided. Pass `token=False` if you don't want to send your token to the server.

    Example:
        ```python
        >>> from huggingface_hub import get_inference_endpoint
        >>> endpoint = get_inference_endpoint("my-text-to-image")
        >>> endpoint
        InferenceEndpoint(name='my-text-to-image', ...)

        # Get status
        >>> endpoint.status
        'running'
        >>> endpoint.url
        'https://68a0f3b5c6ee5c9dcc0e0a01.endpoints.huggingface.cloud'

        # Run inference
        >>> endpoint.client.text_to_image(...)

        # Pause endpoint to save $$$
        >>> endpoint.pause()

        # ...
        # Resume and wait for deployment
        >>> endpoint.resume()
        >>> endpoint.wait()
        >>> endpoint.client.text_to_image(...)
        ```
    """

    # Field in __repr__
    name: str = field(init=False)
    namespace: str
    repository: str = field(init=False)
    status: InferenceEndpointStatus = field(init=False)
    health_route: str = field(init=False)
    url: str | None = field(init=False)

    # Other fields
    framework: str = field(repr=False, init=False)
    revision: str = field(repr=False, init=False)
    task: str = field(repr=False, init=False)
    created_at: datetime = field(repr=False, init=False)
    updated_at: datetime = field(repr=False, init=False)
    type: InferenceEndpointType = field(repr=False, init=False)

    # Raw dict from the API
    raw: dict = field(repr=False)

    # Internal fields
    _token: str | bool | None = field(repr=False, compare=False)
    _api: "HfApi" = field(repr=False, compare=False)

    @classmethod
    def from_raw(
        cls, raw: dict, namespace: str, token: str | bool | None = None, api: Optional["HfApi"] = None
    ) -> "InferenceEndpoint":
        """Initialize object from raw dictionary."""
        if api is None:
            from .hf_api import HfApi

            api = HfApi()
        if token is None:
            token = api.token
        if token is True:
            token = get_token_to_send(token)

        # All other fields are populated in __post_init__
        return cls(raw=raw, namespace=namespace, _token=token, _api=api)

    def __post_init__(self) -> None:
        """Populate fields from raw dictionary."""
        self._populate_from_raw()

    @property
    def client(self) -> "InferenceClient":
        """Returns a client to make predictions on this Inference Endpoint.

        Returns:
            [`InferenceClient`]: an inference client pointing to the deployed endpoint.

        Raises:
            [`InferenceEndpointError`]: If the Inference Endpoint is not yet deployed.
        """
        if self.url is None:
            raise InferenceEndpointError(
                "Cannot create a client for this Inference Endpoint as it is not yet deployed. "
                "Please wait for the Inference Endpoint to be deployed using `endpoint.wait()` and try again."
            )
        from .inference._client import InferenceClient

        return InferenceClient(
            model=self.url,
            token=self._token,  # type: ignore # boolean token shouldn't be possible. In practice it's ok.
        )

    @property
    def async_client(self) -> "AsyncInferenceClient":
        """Returns a client to make predictions on this Inference Endpoint.

        Returns:
            [`AsyncInferenceClient`]: an asyncio-compatible inference client pointing to the deployed endpoint.

        Raises:
            [`InferenceEndpointError`]: If the Inference Endpoint is not yet deployed.
        """
        if self.url is None:
            raise InferenceEndpointError(
                "Cannot create a client for this Inference Endpoint as it is not yet deployed. "
                "Please wait for the Inference Endpoint to be deployed using `endpoint.wait()` and try again."
            )
        from .inference._generated._async_client import AsyncInferenceClient

        return AsyncInferenceClient(
            model=self.url,
            token=self._token,  # type: ignore # boolean token shouldn't be possible. In practice it's ok.
        )

    def wait(self, timeout: int | None = None, refresh_every: int = 5) -> "InferenceEndpoint":
        """Wait for the Inference Endpoint to be deployed.

        Information from the server will be fetched every 1s. If the Inference Endpoint is not deployed after `timeout`
        seconds, a [`InferenceEndpointTimeoutError`] will be raised. The [`InferenceEndpoint`] will be mutated in place with the latest
        data.

        Args:
            timeout (`int`, *optional*):
                The maximum time to wait for the Inference Endpoint to be deployed, in seconds. If `None`, will wait
                indefinitely.
            refresh_every (`int`, *optional*):
                The time to wait between each fetch of the Inference Endpoint status, in seconds. Defaults to 5s.

        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.

        Raises:
            [`InferenceEndpointError`]
                If the Inference Endpoint ended up in a failed state.
            [`InferenceEndpointTimeoutError`]
                If the Inference Endpoint is not deployed after `timeout` seconds.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("`timeout` cannot be negative.")
        if refresh_every <= 0:
            raise ValueError("`refresh_every` must be positive.")

        start = time.time()
        while True:
            if self.status == InferenceEndpointStatus.FAILED:
                raise InferenceEndpointError(
                    f"Inference Endpoint {self.name} failed to deploy. Please check the logs for more information."
                )
            if self.status == InferenceEndpointStatus.UPDATE_FAILED:
                raise InferenceEndpointError(
                    f"Inference Endpoint {self.name} failed to update. Please check the logs for more information."
                )
            if self.status == InferenceEndpointStatus.RUNNING and self.url is not None:
                # Verify the endpoint is actually reachable
                _health_url = f"{self.url.rstrip('/')}/{self.health_route.lstrip('/')}"
                response = get_session().get(_health_url, headers=self._api._build_hf_headers(token=self._token))
                if response.status_code == 200:
                    logger.info("Inference Endpoint is ready to be used.")
                    return self

            if timeout is not None:
                if time.time() - start > timeout:
                    raise InferenceEndpointTimeoutError("Timeout while waiting for Inference Endpoint to be deployed.")
            logger.info(f"Inference Endpoint is not deployed yet ({self.status}). Waiting {refresh_every}s...")
            time.sleep(refresh_every)
            self.fetch()

    def fetch(self) -> "InferenceEndpoint":
        """Fetch latest information about the Inference Endpoint.

        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.
        """
        obj = self._api.get_inference_endpoint(name=self.name, namespace=self.namespace, token=self._token)  # type: ignore [arg-type]
        self.raw = obj.raw
        self._populate_from_raw()
        return self

    def update(
        self,
        *,
        # Compute update
        accelerator: str | None = None,
        instance_size: str | None = None,
        instance_type: str | None = None,
        geo_region: str | None = None,
        min_replica: int | None = None,
        max_replica: int | None = None,
        scale_to_zero_timeout: int | None = None,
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
        secrets: dict[str, str] | None = None,
    ) -> "InferenceEndpoint":
        """Update the Inference Endpoint.

        This method allows the update of either the compute configuration, the deployed model, or both. All arguments are
        optional but at least one must be provided.

        This is an alias for [`HfApi.update_inference_endpoint`]. The current object is mutated in place with the
        latest data from the server.

        Args:
            accelerator (`str`, *optional*):
                The hardware accelerator to be used for inference (e.g. `"cpu"`).
            instance_size (`str`, *optional*):
                The size or type of the instance to be used for hosting the model (e.g. `"x4"`).
            instance_type (`str`, *optional*):
                The cloud instance type where the Inference Endpoint will be deployed (e.g. `"intel-icl"`).
            geo_region (`str`, *optional*):
                The geographic region to move the Inference Endpoint to: `"north-america"` or `"europe"`. The
                platform picks a cloud provider and region there that offers the instance.
            min_replica (`int`, *optional*):
                The minimum number of replicas (instances) to keep running for the Inference Endpoint.
            max_replica (`int`, *optional*):
                The maximum number of replicas (instances) to scale to for the Inference Endpoint.
            scale_to_zero_timeout (`int`, *optional*):
                The duration in minutes before an inactive endpoint is scaled to zero.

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
                Number of accelerators to shard a single model copy across (vLLM and SGLang images). When
                `custom_image` is not given, the image currently configured on the endpoint is fetched and updated
                in place, as the API requires `model.image` as a whole.
            data_parallel_size (`int`, *optional*):
                Number of model copies to run, one per accelerator (vLLM images).
            secrets (`dict[str, str]`, *optional*):
                Secret values to inject in the container environment.
        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.
        """
        # Make API call
        obj = self._api.update_inference_endpoint(
            name=self.name,
            namespace=self.namespace,
            accelerator=accelerator,
            instance_size=instance_size,
            instance_type=instance_type,
            geo_region=geo_region,
            min_replica=min_replica,
            max_replica=max_replica,
            scale_to_zero_timeout=scale_to_zero_timeout,
            repository=repository,
            framework=framework,
            revision=revision,
            task=task,
            custom_image=custom_image,
            container_command=container_command,
            container_args=container_args,
            tensor_parallel_size=tensor_parallel_size,
            data_parallel_size=data_parallel_size,
            secrets=secrets,
            token=self._token,  # type: ignore [arg-type]
        )

        # Mutate current object
        self.raw = obj.raw
        self._populate_from_raw()
        return self

    def pause(self) -> "InferenceEndpoint":
        """Pause the Inference Endpoint.

        A paused Inference Endpoint will not be charged. It can be resumed at any time using [`InferenceEndpoint.resume`].
        This is different from scaling the Inference Endpoint to zero with [`InferenceEndpoint.scale_to_zero`], which
        would be automatically restarted when a request is made to it.

        This is an alias for [`HfApi.pause_inference_endpoint`]. The current object is mutated in place with the
        latest data from the server.

        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.
        """
        obj = self._api.pause_inference_endpoint(name=self.name, namespace=self.namespace, token=self._token)  # type: ignore [arg-type]
        self.raw = obj.raw
        self._populate_from_raw()
        return self

    def resume(self, running_ok: bool = True) -> "InferenceEndpoint":
        """Resume the Inference Endpoint.

        This is an alias for [`HfApi.resume_inference_endpoint`]. The current object is mutated in place with the
        latest data from the server.

        Args:
            running_ok (`bool`, *optional*):
                If `True`, the method will not raise an error if the Inference Endpoint is already running. Defaults to
                `True`.

        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.
        """
        obj = self._api.resume_inference_endpoint(
            name=self.name, namespace=self.namespace, running_ok=running_ok, token=self._token
        )  # type: ignore [arg-type]
        self.raw = obj.raw
        self._populate_from_raw()
        return self

    def scale_to_zero(self) -> "InferenceEndpoint":
        """Scale Inference Endpoint to zero.

        An Inference Endpoint scaled to zero will not be charged. It will be resumed on the next request to it, with a
        cold start delay. This is different from pausing the Inference Endpoint with [`InferenceEndpoint.pause`], which
        would require a manual resume with [`InferenceEndpoint.resume`].

        This is an alias for [`HfApi.scale_to_zero_inference_endpoint`]. The current object is mutated in place with the
        latest data from the server.

        Returns:
            [`InferenceEndpoint`]: the same Inference Endpoint, mutated in place with the latest data.
        """
        obj = self._api.scale_to_zero_inference_endpoint(name=self.name, namespace=self.namespace, token=self._token)  # type: ignore [arg-type]
        self.raw = obj.raw
        self._populate_from_raw()
        return self

    def delete(self) -> None:
        """Delete the Inference Endpoint.

        This operation is not reversible. If you don't want to be charged for an Inference Endpoint, it is preferable
        to pause it with [`InferenceEndpoint.pause`] or scale it to zero with [`InferenceEndpoint.scale_to_zero`].

        This is an alias for [`HfApi.delete_inference_endpoint`].
        """
        self._api.delete_inference_endpoint(name=self.name, namespace=self.namespace, token=self._token)  # type: ignore [arg-type]

    def _populate_from_raw(self) -> None:
        """Populate fields from raw dictionary.

        Called in __post_init__ + each time the Inference Endpoint is updated.
        """
        # Repr fields
        self.name = self.raw["name"]
        self.repository = self.raw["model"]["repository"]
        self.status = self.raw["status"]["state"]
        self.url = self.raw["status"].get("url")
        self.health_route = self.raw["healthRoute"]

        # Other fields
        self.framework = self.raw["model"]["framework"]
        self.revision = self.raw["model"]["revision"]
        self.task = self.raw["model"]["task"]
        self.created_at = parse_datetime(self.raw["status"]["createdAt"])
        self.updated_at = parse_datetime(self.raw["status"]["updatedAt"])
        self.type = self.raw["type"]


@dataclass
class InferenceEndpointHardware:
    """
    Contains information about a hardware configuration available for Inference Endpoints.

    Each instance type and size is listed once, with its availability in each geographic region. The `accelerator`,
    `instance_type` and `instance_size` fields, and optionally one of the `geo_regions`, are exactly the values to
    pass to [`create_inference_endpoint`] (or `hf endpoints deploy`) to deploy on this hardware.

    Args:
        id (`str`):
            Unique hardware identifier, `"<instance_type>-<instance_size>"`, e.g. `"nvidia-l4-x1"`.
        accelerator (`str`):
            The type of hardware accelerator, e.g. `"cpu"`, `"gpu"` or `"neuron"`.
        instance_type (`str`):
            The cloud instance type, e.g. `"nvidia-l4"`.
        instance_size (`str`):
            The instance size multiplier, e.g. `"x1"`.
        architecture (`str`):
            Human-readable hardware description, e.g. `"Nvidia L4"`.
        num_accelerators (`int`):
            Number of accelerator units per replica.
        num_cpus (`int`, *optional*):
            Number of vCPUs per replica. CPU instances only, `None` otherwise.
        memory_gb (`float`, *optional*):
            RAM per replica, in GB. CPU instances only, `None` otherwise.
        gpu_memory_gb (`int`, *optional*):
            Total accelerator memory per replica, in GB (i.e. summed over `num_accelerators`). `None` for CPU
            instances.
        price_per_hour (`float`):
            Cost per replica per hour, in USD, the highest across the cloud providers offering it.
        geo_regions (`dict[str, str]`):
            Availability per geographic region, e.g. `{"north-america": "available", "europe": "low_availability"}`.
            Values are `"available"`, `"low_availability"` or `"not_available"`.
        deprecated (`bool`):
            Whether the hardware is no longer offered for new Inference Endpoints.
        reserved (`bool`):
            Whether the hardware is only usable by namespaces with a quota for it.
        max_accelerators (`int`):
            Maximum number of accelerators of this type the namespace is allowed to run.
        used_accelerators (`int`):
            Number of accelerators of this type currently used by the namespace.

    Example:
        ```python
        >>> from huggingface_hub import list_inference_endpoints_hardware
        >>> hardware = list_inference_endpoints_hardware()
        >>> hardware[0]
        InferenceEndpointHardware(id='nvidia-l4-x1', accelerator='gpu', instance_type='nvidia-l4', ...)
        ```
    """

    id: str
    accelerator: str
    instance_type: str
    instance_size: str
    architecture: str
    num_accelerators: int
    num_cpus: int | None
    memory_gb: float | None
    gpu_memory_gb: int | None
    price_per_hour: float
    geo_regions: dict[str, str]
    deprecated: bool
    reserved: bool
    max_accelerators: int
    used_accelerators: int

    @classmethod
    def from_raw(cls, raw: dict) -> "InferenceEndpointHardware":
        """Initialize object from a raw compute dictionary of the API response."""
        quota = raw["quota"]
        # The host's vCPUs and RAM are only meaningful to customers on CPU instances.
        is_cpu = raw["accelerator"] == "cpu"
        return cls(
            id=f"{raw['instanceType']}-{raw['instanceSize']}",
            accelerator=raw["accelerator"],
            instance_type=raw["instanceType"],
            instance_size=raw["instanceSize"],
            architecture=raw["architecture"],
            num_accelerators=raw["numAccelerators"],
            num_cpus=raw.get("numCpus") if is_cpu else None,
            memory_gb=raw["memoryGb"] if is_cpu else None,
            gpu_memory_gb=raw.get("gpuMemoryGb"),
            price_per_hour=raw["pricePerHour"],
            geo_regions={geo["geoRegionName"]: geo["computeStatus"] for geo in raw["geoRegions"]},
            deprecated=raw["deprecated"],
            reserved=raw["reserved"],
            max_accelerators=quota["maxAccelerators"],
            used_accelerators=quota["usedAccelerators"],
        )


@dataclass
class InferenceCatalogRecipe:
    """
    Contains information about a pre-tested way of deploying a model from the Inference Catalog.

    A recipe is a hardware and engine combination that the Inference Endpoints team has tested for a given model. A
    model usually has one recipe, but it can have several (e.g. a GPU one and a Neuron one, or one per GGUF quant).

    Args:
        id (`str`):
            The public recipe id, to pass to [`create_inference_endpoint_from_catalog`] as `recipe_id`.
        accelerator (`str`):
            The type of hardware accelerator the recipe runs on, e.g. `"cpu"`, `"gpu"` or `"neuron"`.
        engine (`str`):
            The inference engine the recipe runs, e.g. `"vllm"`, `"llamacpp"`, `"tei"` or `"sglang"`.
        gguf_file (`str`, *optional*):
            The GGUF file deployed by the recipe. Only set for `"llamacpp"` recipes.
        revision (`str`, *optional*):
            The model revision the recipe is pinned to, if any.
        label (`str`, *optional*):
            A short label telling recipes of the same model apart, e.g. `"Low latency"` or `"Long context"`.
        default_instance (`str`, *optional*):
            The instance the recipe deploys on by default, e.g. `"nvidia-l4-x1"`.
    """

    id: str
    accelerator: str
    engine: str
    gguf_file: str | None
    revision: str | None
    label: str | None = None
    default_instance: str | None = None

    @classmethod
    def from_raw(cls, raw: dict) -> "InferenceCatalogRecipe":
        """Initialize object from a raw recipe dictionary, nested under a model in the API response."""
        return cls(
            id=raw["publicId"],
            accelerator=raw["accelerator"],
            engine=raw["engineType"],
            gguf_file=raw.get("ggufFile"),
            revision=raw.get("revision"),
            label=raw.get("customLabel"),
            default_instance=raw.get("defaultInstance"),
        )


@dataclass
class InferenceCatalogModel:
    """
    Contains information about a model available in the Inference Catalog.

    Args:
        repo_id (`str`):
            The id of the model repository on the Hub, e.g. `"meta-llama/Llama-3.1-8B-Instruct"`.
        name (`str`):
            The model name, i.e. the part of `repo_id` after the author, e.g. `"Llama-3.1-8B-Instruct"`.
        author (`str`):
            The author of the model repository, e.g. `"meta-llama"`.
        license (`str`):
            The license of the model, e.g. `"Apache 2.0"`.
        task (`str`):
            The task the model is deployed on, e.g. `"text-generation"`.
        created_at (`datetime`):
            The date the model was added to the catalog.
        recipes (`list[InferenceCatalogRecipe]`):
            The tested ways of deploying this model.

    Example:
        ```python
        >>> from huggingface_hub import list_inference_catalog
        >>> catalog = list_inference_catalog(engine="vllm")
        >>> catalog[0]
        InferenceCatalogModel(repo_id='Qwen/Qwen2.5-Coder-7B-Instruct', name='Qwen2.5-Coder-7B-Instruct', ...)
        ```
    """

    repo_id: str
    name: str
    author: str
    license: str
    task: str
    created_at: datetime
    recipes: list[InferenceCatalogRecipe]

    @classmethod
    def from_raw(cls, raw: dict) -> "InferenceCatalogModel":
        """Initialize object from a raw catalog item dictionary."""
        return cls(
            repo_id=raw["repoId"],
            name=raw["modelName"],
            author=raw["authorName"],
            license=raw["license"],
            task=raw["task"],
            created_at=parse_datetime(raw["createdAt"]),
            recipes=[InferenceCatalogRecipe.from_raw(recipe) for recipe in raw["recipes"]],
        )
