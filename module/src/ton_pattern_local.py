"""Локальная оценка совместных вероятностей по двум файлам TON Center v3.

Доступны только расчёты по файлам. Нет доступа к сети, кошельку или заявкам.
"""

from __future__ import annotations

import argparse
import sys
import time
from hashlib import sha256

import ton_joint_model as joint
import ton_verified_local as local
from tonml.core import encode, iso

RELEASE = "2daf9d2f01eed9595a1fd15eddb5367c353451de0c9560698ab67f65fce9444b"
ISSUED_NS = 1798626304149137000
SCHEMA = "ton-pattern-local-v1"
PRIMARY = "adjacent_blend"
FIELDS = ("any", "adjacent", "single", "all")
CHECKS = ("timeliness_verified", "input_completeness_verified", "source_authenticated")
Reject = local.Reject


def _safe(result, flags):
    return all(type(result[k]) is type(v) and result[k] == v for k, v in flags.items())


def _combine(prior, state):
    """Keep both released answers intact. Joint receives the complete clock answer."""
    h, risk = prior["horizon"], prior["risk"]
    t0 = h["t0"]
    local._need(
        type(t0) is int and t0 * 10**9 >= state["issued_ns"] == ISSUED_NS,
        "Запуск раньше выпуска совместной модели. Допустимо с 30.12.2026 10:25:05 UTC.",
    )
    local._need(
        (t0 + 15) * 10**9 <= time.time_ns(),
        "Первые 15 секунд ещё не завершились.",
    )
    local._need(
        prior["schema"] == "ton-verified-local-v1"
        and prior["source"] == "local_files"
        and all(prior[k] is False for k in CHECKS)
        and _safe(prior, local.horizon.SAFE)
        and _safe(h, local.horizon.SAFE)
        and _safe(risk, local.risk.SAFE)
        and risk["model"] == local.RISK
        and h["model"] == joint.CLOCK == local.HORIZON
        and risk["clock_seconds"] == [15, 20, 80]
        and set(h["profiles"]) == set(risk["profiles"]) == set(joint.AMOUNTS)
        and all(
            risk[key] == h[key]
            for key in (
                "t0",
                "token_sha256",
                "prefix_sha256",
                "chain_sha256",
                "levels_sha256",
            )
        ),
        "Несовместимые входы или выпуски Risk и Clocks.",
    )
    for k in joint.AMOUNTS:
        c, r = h["profiles"][k], risk["profiles"][k]
        local._need(
            c["status"] == r["status"]
            and c["stake_nanoton"] == r["stake_nanoton"] == int(k)
            and (
                c["p_up20"]["80"]["transition"]
                == r["frequency"][-1]
                == r["conditional"][-1]
                if r["status"] == "ok"
                else r["conditional"] is r["frequency"] is None
            ),
            "Различаются доступность суммы или оценка на +80 с.",
        )
    answer = joint.project(h, state)
    local._need(
        answer["model"] == RELEASE
        and _safe(answer, joint.SAFE)
        and answer["clock_sha256"] == sha256(encode(h)).hexdigest(),
        "Изменился исходный прогноз по срокам.",
    )
    return {
        **prior,
        "schema": SCHEMA,
        "joint": answer,
        "primary_model": PRIMARY,
        "model_parameters": dict(state["params"]),
        "joint_issued_ns": ISSUED_NS,
        **joint.SAFE,
    }


def load():
    """Verify pinned models once. Each prediction makes one call to TON Local."""
    state = joint.load(RELEASE)
    local._need(
        state["id"] == RELEASE
        and state["issued_ns"] == ISSUED_NS
        and state["base"]["id"] == state["parent"] == local.HORIZON
        and joint.MODELS[0] == PRIMARY
        and _safe(state, joint.SAFE),
        "Не подтверждён выпуск совместной модели.",
    )
    predict_local = local.load()

    def predict(factory, prefix_file, expected=None):
        try:
            return _combine(
                predict_local(factory, prefix_file, expected=expected), state
            )
        except Reject:
            raise
        except ImportError:
            raise
        except Exception:  # noqa: BLE001
            raise Reject("Не пройдена проверка совместного прогноза.") from None

    return predict


def _pct(p):
    if 0 < p < 0.00001:
        return "<0,001%"
    if 0.99999 < p < 1:
        return ">99,999%"
    return f"{100 * p:.3f}%".replace(".", ",")


def human(result):
    answer = result["joint"]
    lines = [
        "TON · совместная оценка для четырёх сроков",
        f"Запуск {iso(answer['t0'])} · {answer['token_sha256'][:12]} · {PRIMARY}",
        "Цель — не менее +20% к сумме входа после расходов при условной выплате.",
        "Первые 15 с · условный вход +20 с · допуск цены 5%.",
        "Полная продажа на +50, +80, +140 или +200 с от запуска.",
        "",
        f"{'Сумма, TON':<12}{'Любая из 4':>14}{'Соседние':>14}{'Ровно 1':>14}{'На всех 4':>14}",
    ]
    for k, amount in zip(joint.AMOUNTS, ("0,1", "0,5", "1", "2"), strict=True):
        profile = answer["profiles"][k]
        if profile["status"] == "ok":
            events = profile["models"][PRIMARY]["events"]
            cells = [_pct(events[name]) for name in FIELDS]
        else:
            cells = [{"blocked": "блок.", "unavailable": "—"}[profile["status"]]] * len(
                FIELDS
            )
        lines.append(f"{amount:<12}" + "".join(f"{cell:>14}" for cell in cells))
    lines.extend(
        [
            "",
            "«Любая из 4» означает достижение цели хотя бы на одной из четырёх отметок.",
            "«Соседние» означает хотя бы одну пару соседних отметок с достижением цели.",
            "События пересекаются. Складывать вероятности по строке нельзя.",
            "Каждый срок — отдельный сценарий полной продажи. Выбрать лучший срок заранее расчёт не позволяет.",
            "«блок.» — сработал фильтр. «—» — оценка недоступна.",
            "",
            "Обе суммы SHA-256 совпали."
            if result["matched_expected_sha256"]
            else "Внешние SHA-256 не заданы.",
            "Источник, полнота и время получения файлов не подтверждены. Заявки отключены.",
        ]
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--files", required=True, nargs=2, metavar=("FACTORY", "PREFIX")
    )
    parser.add_argument(
        "--expect", nargs=2, metavar=("FACTORY_SHA256", "PREFIX_SHA256")
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        answer = load()(*args.files, expected=args.expect)
        text = encode(answer).decode("utf-8") if args.json else human(answer) + "\n"
    except Reject as exc:
        print("Отказ.", exc, file=sys.stderr)
        return 2
    except ImportError:
        print(
            "Отказ. Проверьте комплект и установите зависимости из requirements.txt (numpy, pytoniq-core).",
            file=sys.stderr,
        )
        return 2
    except Exception:  # noqa: BLE001
        print("Отказ. Не удалось проверить выпуски или расчёт.", file=sys.stderr)
        return 2
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
