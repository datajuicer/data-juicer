"""Ray lifecycle is independent of which files a partial run selects."""

import pytest


@pytest.fixture
def ray_cluster():
    """Borrow an existing driver, or connect using the environment's Ray address."""
    ray = pytest.importorskip("ray")
    owned = not ray.is_initialized()
    if owned:
        ray.init()
    try:
        yield ray
    finally:
        if owned:
            ray.shutdown()


@pytest.fixture(scope="module")
def isolated_ray_cluster(request):
    """Run a module's topology-sensitive tests on a private logical cluster."""
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        pytest.fail("An active Ray driver would invalidate this test. Run tests/run.py --tag ray-isolated.")
    resources = request.node.get_closest_marker("ray_resources")
    if resources is None:
        pytest.fail("Declare the module's cluster size with pytestmark = pytest.mark.ray_resources(...)")
    ray.init(address="local", include_dashboard=False, log_to_driver=False, **resources.kwargs)
    try:
        yield ray
    finally:
        ray.shutdown()
