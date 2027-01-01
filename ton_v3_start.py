"""Use the project or the unpacked kit while keeping input paths caller-relative."""

import sys
from pathlib import Path


def block_network(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Inference is offline")


def main():
    if sys.version_info < (3, 11):  # noqa: UP036 - guide older interpreters
        print("Нужен Python 3.11 или новее.", file=sys.stderr)
        return 2
    here = Path(__file__).resolve().parent
    base = here if (here / "ton_v3/__init__.py").is_file() else here / "model"
    if base.resolve() != base or not (base / "ton_v3/__init__.py").is_file():
        print("Распакуйте архив полностью.", file=sys.stderr)
        return 2
    sys.path.insert(0, str(base))
    sys.addaudithook(block_network)
    from ton_v2.release import Reject
    from ton_v3 import cli

    try:
        return cli.main()
    except FileExistsError:
        print("Файл уже существует. Выберите новое имя журнала.", file=sys.stderr)
    except Reject:
        print(
            "Вход отклонён. Проверьте обе страницы, время и контрольные суммы.",
            file=sys.stderr,
        )
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, OverflowError):
        print(
            "Проверка данных не пройдена. Проверьте комплект и пути к входным файлам.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        print(
            "Не загружен модуль",
            exc.name,
            ". Проверьте зависимости выбранного режима.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
