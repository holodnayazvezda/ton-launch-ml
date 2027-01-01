"""Preserve the caller's working directory when opening TON-V2.command."""

import runpy
import sys
from pathlib import Path


def main():
    if sys.version_info < (3, 11):  # noqa: UP036 - readable error before importing the ML package
        print("Нужен Python 3.11 или новее.", file=sys.stderr)
        return 2
    folder = Path(__file__).resolve().parent
    root = folder if (folder / "ton_v2/__init__.py").is_file() else folder / "model"
    if root.resolve() != root or not (root / "ton_v2/__init__.py").is_file():
        print("Распакуйте архив полностью.", file=sys.stderr)
        return 2
    sys.path.insert(0, str(root))
    if sys.argv[1:2] == ["followup"]:
        if not (root / "ton_v2/followup.py").is_file():
            print(
                "Для расчёта новых исходов нужен полный рабочий проект с индексом. Для готовых примеров запустите --replay.",
                file=sys.stderr,
            )
            return 2
        del sys.argv[1]
        try:
            from ton_v2.followup import main as follow

            return follow()
        except ImportError as exc:
            print(
                "Для followup нужно исследовательское окружение проекта. Не удалось загрузить",
                exc.name,
                file=sys.stderr,
            )
            return 2
    if sys.argv[1:2] == ["capture"]:
        del sys.argv[1]
        from ton_v2.snapshot import main as collect

        return collect()
    if sys.argv[1:2] == ["refit"]:
        del sys.argv[1]
        try:
            runpy.run_module("ton_v2.refit", run_name="__main__")
        except ImportError:
            print(
                "Для повторного обучения установите зависимости из requirements-refit.txt.",
                file=sys.stderr,
            )
            return 2
        except FileExistsError:
            print("Выберите новое имя выходного файла.", file=sys.stderr)
            return 2
        return 0
    from ton_v2.cli import main as show

    return show()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
