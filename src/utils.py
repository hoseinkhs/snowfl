from importlib import import_module

def get_func_from_config(class_type: str):
    module_name, class_name = class_type["class"].rsplit(".", 1)
    return getattr(import_module(module_name), class_name)
