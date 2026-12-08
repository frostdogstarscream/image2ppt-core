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
    independent_bindings: dict[str, set[ModuleType]] = {}

    class Facade(ModuleType):
        def __setattr__(self, name, value):
            if name.startswith("__"):
                return super().__setattr__(name, value)
            original = vars(self).get(name)
            if name in vars(self) and value is original:
                return
            stack = self.__patch_history__.setdefault(name, [])
            # An independent binding may match an outer patch only by coincidence.
            independent = independent_bindings.setdefault(name, set())
            if stack and value is stack[-1][0]:
                _, modified = stack.pop()
                for target in modified:
                    if target in independent:
                        continue
                    if name in vars(target) and vars(target)[name] is original:
                        setattr(target, name, value)
                    else:
                        independent.add(target)
                if not stack:
                    del independent_bindings[name]
                    del self.__patch_history__[name]
            else:
                modified = []
                for target in (*modules, *(sys.modules.get(key) for key in consumer_names)):
                    if target is None or target in independent or name not in vars(target):
                        continue
                    if vars(target)[name] is original:
                        setattr(target, name, value)
                        modified.append(target)
                    else:
                        independent.add(target)
                stack.append((original, modified))
            super().__setattr__(name, value)

    facade = sys.modules[module_name]
    facade.__patch_history__: dict[str, list[tuple[object, list[ModuleType]]]] = {}
    facade.__class__ = Facade
