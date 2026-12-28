from .tracer import Tracer


def _call_tracer(method, *args):
    """Ray workers may not share the driver's mode flag. Dispatch on the bound method."""
    if hasattr(method, "remote"):
        import ray

        return ray.get(method.remote(*args))
    return method(*args)


def check_tracer_collect_complete(tracer_instance, op_name):
    return _call_tracer(tracer_instance.is_collection_complete, op_name)


def should_trace_op(tracer_instance, op_name):
    return _call_tracer(tracer_instance.should_trace_op, op_name)


def collect_for_mapper(tracer_instance, op_name, original_sample_dict, processed_sample_dict, text_key):
    _call_tracer(tracer_instance.collect_mapper_sample, op_name, original_sample_dict, processed_sample_dict, text_key)


def collect_for_filter(tracer_instance, op_name, sample, should_keep):
    _call_tracer(tracer_instance.collect_filter_sample, op_name, sample, should_keep)
