"""Two observations of one archived token, using a single local session."""

import json

from ton_v2.release import rt
from ton_v3_plus.local_api import Session


def main():
    session = Session()
    factory_file, master_file, pins = rt.example_pairs()[1][0]
    factory, master = factory_file.read_bytes(), master_file.read_bytes()

    for age, until in ((15, 1798631013), (80, 1798631078)):
        r = session.forecast(
            factory,
            master,
            age=age,
            covered_until_utc_exclusive=until,
            expected_pages=pins,
        )
        print(f"+{age} с", r.reason or "прогноз доступен")
        if r.policy_state is not None:
            stake = r.policy_stake_nanoton
            print(
                "Правило",
                r.policy_source,
                r.policy_state,
                r.policy_reason,
                f"{stake / 1e9:g} TON" if stake is not None else "сумма не выбрана",
            )
        if r.demand is not None:
            print(
                "Покупка другим адресом",
                f"базовая оценка {r.demand.probability:.2%}",
                f"по потоку {r.demand.process_probability:.2%}",
                f"смесь {r.demand.blended_probability:.2%}",
            )
        for q in r.profiles:
            size = q.stake_nanoton / 1e9
            if not q.available:
                print(size, q.reason)
                continue
            print(size, f"P(плюс) {q.p_positive:.2%}", end=" ")
            if age == 15:
                print(f"ROI отбора {q.policy_capped_roi:+.2%}", end=" ")
            print(f"Средний ROI выплат {q.mean_capped_roi:+.2%}")
        # При необходимости сохраните или передайте результат в своей программе.
        payload = json.dumps(r.as_dict(), ensure_ascii=False, allow_nan=False)
    return payload


if __name__ == "__main__":
    main()
