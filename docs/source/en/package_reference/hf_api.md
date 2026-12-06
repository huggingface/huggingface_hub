<!--⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.
-->

# HfApi Client

Below is the documentation for the `HfApi` class, which serves as a Python wrapper for the Hugging Face Hub's API.

All methods from the `HfApi` are also accessible from the package's root directly. Both approaches are detailed below.

Using the root method is more straightforward but the [`HfApi`] class gives you more flexibility.
In particular, you can pass a token that will be reused in all HTTP calls. This is different
from `hf auth login` or [`login`] as the token is not persisted on the machine.
It is also possible to provide a different endpoint or configure a custom user-agent.

```python
from huggingface_hub import HfApi, list_models

# Use root method
models = list_models()

# Or configure a HfApi client
hf_api = HfApi(
    endpoint="https://huggingface.co", # Can be a Private Hub endpoint.
    token="hf_xxx", # Token is not persisted on the machine.
)
models = hf_api.list_models()
```

## HfApi

[[autodoc]] HfApi

## API Dataclasses

### AccessRequest

[[autodoc]] huggingface_hub.hf_api.AccessRequest

### BucketFile

[[autodoc]] huggingface_hub.BucketFile

### BucketFileMetadata

[[autodoc]] huggingface_hub.BucketFileMetadata

### BucketFolder

[[autodoc]] huggingface_hub.BucketFolder

### BucketInfo

[[autodoc]] huggingface_hub.BucketInfo

### BucketUrl

[[autodoc]] huggingface_hub.BucketUrl

### DatasetLeaderboardEntry

[[autodoc]] huggingface_hub.hf_api.DatasetLeaderboardEntry

### EvalResultEntry

[[autodoc]] huggingface_hub.hf_api.EvalResultEntry

### SyncOperation

[[autodoc]] huggingface_hub.SyncOperation

### SyncPlan

[[autodoc]] huggingface_hub.SyncPlan

### CommitInfo

[[autodoc]] huggingface_hub.hf_api.CommitInfo

### CreditBalance

[[autodoc]] huggingface_hub.hf_api.CreditBalance

### CreditsInfo

[[autodoc]] huggingface_hub.hf_api.CreditsInfo

### CreditsPurchaseLink

[[autodoc]] huggingface_hub.hf_api.CreditsPurchaseLink

### DatasetInfo

[[autodoc]] huggingface_hub.hf_api.DatasetInfo

### DryRunFileInfo

[[autodoc]] huggingface_hub.DryRunFileInfo

### DuplicatedRepoUrl

[[autodoc]] huggingface_hub.hf_api.DuplicatedRepoUrl

### GitRefInfo

[[autodoc]] huggingface_hub.hf_api.GitRefInfo

### GitCommitInfo

[[autodoc]] huggingface_hub.hf_api.GitCommitInfo

### GitRefs

[[autodoc]] huggingface_hub.hf_api.GitRefs

### InferenceProviderMapping

[[autodoc]] huggingface_hub.hf_api.InferenceProviderMapping

### KernelInfo

[[autodoc]] huggingface_hub.hf_api.KernelInfo

### LFSFileInfo

[[autodoc]] huggingface_hub.hf_api.LFSFileInfo

### ModelInfo

[[autodoc]] huggingface_hub.hf_api.ModelInfo

### Organization

[[autodoc]] huggingface_hub.hf_api.Organization

### RepoSibling

[[autodoc]] huggingface_hub.hf_api.RepoSibling

### RepoFile

[[autodoc]] huggingface_hub.hf_api.RepoFile

### RepoFolder

[[autodoc]] huggingface_hub.hf_api.RepoFolder

### RepoStorageInfo

[[autodoc]] huggingface_hub.hf_api.RepoStorageInfo

### RepoUrl

[[autodoc]] huggingface_hub.hf_api.RepoUrl

### ResourceGroup

[[autodoc]] huggingface_hub.hf_api.ResourceGroup

### SafetensorsRepoMetadata

[[autodoc]] huggingface_hub.utils.SafetensorsRepoMetadata

### SafetensorsFileMetadata

[[autodoc]] huggingface_hub.utils.SafetensorsFileMetadata

### SpaceInfo

[[autodoc]] huggingface_hub.hf_api.SpaceInfo

### SpaceSearchResult

[[autodoc]] huggingface_hub._space_api.SpaceSearchResult

### TensorInfo

[[autodoc]] huggingface_hub.utils.TensorInfo

### User

[[autodoc]] huggingface_hub.hf_api.User

### UserLikes

[[autodoc]] huggingface_hub.hf_api.UserLikes

### WebhookInfo

[[autodoc]] huggingface_hub.hf_api.WebhookInfo

### WebhookWatchedItem

[[autodoc]] huggingface_hub.hf_api.WebhookWatchedItem

## CommitOperation

Below are the supported values for [`CommitOperation`]:

[[autodoc]] CommitOperationAdd

[[autodoc]] CommitOperationDelete

[[autodoc]] CommitOperationCopy

## CommitScheduler

[[autodoc]] CommitScheduler
