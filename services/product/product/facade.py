"""Resolve package exports and forward historical patch points to their implementations."""
from importlib import import_module
import sys
from types import ModuleType


def lazy_exports(namespace, symbols, *, aliases=None, modules=None):
    """Build PEP 562 hooks from explicit symbol, alias and module exports."""
    targets = {name: (module, name) for module, names in symbols.items() for name in names}
    targets.update(aliases or {})
    targets.update({name: (module, None) for name, module in (modules or {}).items()})

    def __getattr__(name):
        if name not in targets:
            raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
        module, attribute = targets[name]
        implementation = import_module(module, namespace['__package__'])
        value = implementation if attribute is None else getattr(implementation, attribute)
        namespace[name] = value
        return value

    def __dir__():
        return sorted(namespace.keys() | targets.keys())

    return list(targets), __getattr__, __dir__


def install_facade(module_name, modules, consumer_names=()):
    class Facade(ModuleType):
        def __setattr__(self, name, value):
            if name.startswith("__"):
                return super().__setattr__(name, value)
            original = vars(self).get(name)
            for module in modules:
                if name in vars(module) and vars(module)[name] is original:
                    setattr(module, name, value)
            for consumer_name in consumer_names:
                consumer = sys.modules.get(consumer_name)
                if consumer is not None and name in vars(consumer) and vars(consumer)[name] is original:
                    setattr(consumer, name, value)
            super().__setattr__(name, value)

    sys.modules[module_name].__class__ = Facade
