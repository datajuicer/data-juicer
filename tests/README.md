# Selecting tests and running Ray tests

Run each group in a separate process from the repository root.

```sh
python tests/run.py --mode regression --tag standalone
python tests/run.py --mode regression --tag ray
python tests/run.py --mode regression --tag ray-isolated
```

Use `--collect-only` to preview selected node IDs. In `--mode partial` the
runner combines these rules for the diff against `origin/main` before routing
individual tests to environments. Every partial run includes the config smoke
tests in `tests/config/test_config.py`.

| Changed files | Additional tests |
| --- | --- |
| Any file under `data_juicer/core/` | All of `tests/core/` |
| Any file under `data_juicer/config/`, including YAML | `tests/config/`; the main config and its defaults also select Ray executor and compute-flow tests |
| Operator package `__init__.py` | Check registration against `config_all.yaml` in addition to any explicit dependencies |
| Shared Python modules in `data_juicer/ops/` | Corresponding tests plus explicitly mapped dependents, such as the Ray fusion tests |
| Individual operators and other Python modules | Corresponding test file, if present |
| `data_juicer/utils/config_utils.py` or `data_juicer/ops/base_op.py` | Direct tests, explicit dependents and all of `tests/core/elasticjuicer/` |
| Individual test files | Changed tests that still exist |
| Nested `conftest.py` | Tests under its directory, including subdirectories |
| Other Python test helpers and package initializers | Their directory tree. Root helpers, static imports of that subtree from other test directories, or unparseable sources trigger full collection |
| `tests/run.py` or `tests/conftest.py` | Full collection |

If a Python source under `data_juicer/` has no matching test, package rule,
or explicit dependency, the runner logs the unmapped paths and collects the
full suite for the requested tag. This also covers unmapped old paths when
files are deleted or renamed. To keep a run targeted, add a corresponding
test or link existing tests in `_PARTIAL_TEST_DEPENDENCIES`. Partial selection
does not resolve dynamic imports or trace production dependencies transitively. Scheduled regression runs cover all groups.

## Choosing a fixture

- Ordinary tests default to `standalone`. Existing `TEST_TAG` declarations
  still select their groups when neither Ray fixture is requested.
- Request `ray_cluster` to run in the `ray` group. The fixture borrows an
  initialized driver or calls `ray.init()` using the configured Ray address.
  Clean up your own actors and restore changes to global settings.
- Request `isolated_ray_cluster` when the test needs a fixed resource budget
  or the workers must see files local to the driver. The `ray-isolated`
  process starts a local cluster on demand and shares it within that module.
  Declare its resource options once at module scope.

```python
import pytest

pytestmark = pytest.mark.ray_resources(num_cpus=2, num_gpus=0)


def test_ordinary():
    assert 1 + 1 == 2


def test_remote_task(ray_cluster):
    assert ray_cluster.get(ray_cluster.remote(lambda: 42).remote()) == 42


def test_fixed_budget(isolated_ray_cluster):
    assert isolated_ray_cluster.cluster_resources()["CPU"] == 2
```

For a `unittest.TestCase` method use `@pytest.mark.usefixtures("ray_cluster")`
or `@pytest.mark.usefixtures("isolated_ray_cluster")`. The fixture determines
the group for each item, including indirect fixture dependencies. The
`ray_resources` marker alone does not move tests between groups.
