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

    def targets(stack, extra=()):
        # A patched consumer can be absent from sys.modules until after attribute undo.
        tracked = (target for _, modified in stack for target in modified)
        visible = (sys.modules.get(key) for key in consumer_names)
        seen_ids: set[int] = set()
        for target in (*extra, *tracked, *modules, *visible):
            if target is not None and id(target) not in seen_ids:
                seen_ids.add(id(target))
                yield target

    class Facade(ModuleType):
        def __setattr__(self, name, value):
            if name.startswith("__"):
                return super().__setattr__(name, value)
            original = vars(self).get(name)
            unchanged = name in vars(self) and value is original
            stack = self.__patch_history__.get(name)
            # An install can reuse an earlier value. Only manual writes infer intent from identity.
            frame = sys._getframe(1)
            caller_self = frame.f_locals.get("self")
            caller_class = type(caller_self).__name__ if caller_self is not None else ""
            caller = (caller_class, frame.f_code.co_name)
            if caller in (("MonkeyPatch", "setattr"), ("_patch", "__enter__")):
                mode = "push"
            elif caller in (("MonkeyPatch", "undo"), ("_patch", "__exit__")):
                if not stack:
                    return super().__setattr__(name, value)
                mode = "pop"
            elif unchanged:
                return
            else:
                mode = "pop" if stack and value is stack[-1][0] else "push"
            if stack is None:
                stack = self.__patch_history__[name] = []
            # An independent binding may match an outer patch only by coincidence.
            independent = independent_bindings.setdefault(name, set())
            if mode == "pop":
                previous, modified = stack.pop()
                modified_set = set(modified)
                for target in targets(stack, modified):
                    if target in independent or name not in vars(target):
                        continue
                    if vars(target)[name] is not original:
                        independent.add(target)
                    elif target in modified_set:
                        setattr(target, name, previous)
                    elif previous is not original:
                        # A consumer loaded inside this layer keeps the binding it imported.
                        independent.add(target)
                if not stack:
                    del independent_bindings[name]
                    del self.__patch_history__[name]
            elif unchanged:
                for target in targets(stack):
                    if target not in independent and name in vars(target) and vars(target)[name] is not original:
                        independent.add(target)
                stack.append((original, []))
            else:
                modified = []
                for target in targets(stack):
                    if target in independent or name not in vars(target):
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
