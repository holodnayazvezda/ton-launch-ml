"""Portable entry point for the workspace and the extracted ZIP."""

from __future__ import annotations

import sys
from pathlib import Path


def main():
    if sys.version_info < (3, 11):  # noqa: UP036
        print("Нужен Python 3.11 или новее.", file=sys.stderr)
        return 2
    sys.dont_write_bytecode = True
    here = Path(__file__).resolve().parent
    base = here / "model" if (here / "SHA256SUMS").is_file() else here
    if base.resolve() != base or not (base / "ton_v3_plus/__init__.py").is_file():
        print("Распакуйте архив полностью.", file=sys.stderr)
        return 2
    sys.path.insert(0, str(base))
    from ton_v2.release import Reject
    from ton_v3_plus import cli

    try:
        return cli.main()
    except FileExistsError:
        print("Папка существует. Для наблюдения нужна новая папка.", file=sys.stderr)
    except Reject:
        print(
            "Страницы не прошли проверку. Для --files нужны pytoniq-core, страница Factory и операции первых 15 секунд или 80 секунд для второго прогноза.",
            file=sys.stderr,
        )
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, OverflowError):
        print(
            "Проверка не пройдена. Проверьте комплект, пути, номер сигнала и параметры запуска.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        print(
            f"Модуль {exc.name} не загружен. Сверьте комплект и requirements.txt.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
