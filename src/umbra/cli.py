"""Command line entry point.

    python -m umbra.cli run --city mysuru
    python -m umbra.cli plan --city mysuru --budget 40000000
    python -m umbra.cli serve
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import optimize, pipeline
from .config import CITIES, DEFAULT_CITY


def _log(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> int:
    art = pipeline.run(args.city, use_satellite=args.satellite, grid=args.grid)
    s = art.summary
    m = s["model"]

    print()
    print(f"  {art.city.name}, {art.city.country}   [{s['data_source']} data]")
    print(f"  {'-' * 62}")
    print(f"  cells                 {s['cells']:,} H3 r9 (~0.105 km2 each)")
    print(f"  population            {s['population']:,.0f}")
    print(f"  outdoor workers       {s['outdoor_workers']:,.0f}")
    print(f"  surface temperature   {s['mean_lst_c']:.1f} C mean, "
          f"{s['max_lst_c']:.1f} C max, {s['lst_range_c']:.1f} C intra-city range")
    print(f"  mean WBGT             {s['mean_wbgt_c']:.1f} C")
    print(f"  exposure above 'high' {s['share_above_high_threshold'] * 100:.1f}% "
          f"({s['pop_above_high_threshold']:,.0f} people)")
    print()
    print("  LST surrogate")
    print(f"  {'-' * 62}")
    print(f"  MAE                   {m['mae_c']:.2f} C   "
          f"(mean-predictor baseline {m['baseline_mae_c']:.2f} C)")
    print(f"  RMSE                  {m['rmse_c']:.2f} C")
    print(f"  R2                    {m['r2']:.3f}")
    print(f"  validation            spatial block holdout, "
          f"{m['n_train']} train / {m['n_test']} test cells")
    top = sorted(m["feature_importance"].items(), key=lambda kv: -kv[1])[:4]
    print("  top features          " + ", ".join(f"{k} {v*100:.0f}%" for k, v in top))
    print()
    print(f"  {len(art.candidates):,} viable (cell, intervention) candidates")
    print(f"  pipeline completed in {art.elapsed_s:.1f}s")
    print()
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    art = pipeline.run(args.city, use_satellite=args.satellite, grid=args.grid)
    plan = optimize.build_plan(art.candidates, art.hexes, art.city, args.budget)

    cur = art.city.currency
    print()
    print(f"  Cooling plan for {art.city.name} — budget {cur} {args.budget:,.0f}")
    print(f"  {'-' * 62}")
    print(f"  committed             {cur} {plan.spent_local:,.0f} "
          f"across {plan.cells_treated} cells")
    print(f"  people reached        {plan.people_reached:,.0f} (exposure weighted)")
    print(f"  relief                {plan.total_person_degrees:,.0f} person-degrees WBGT")
    print(f"  mean cooling          {abs(plan.mean_delta_wbgt_c):.2f} C WBGT per treated cell")
    print(f"  best cell             {abs(plan.max_delta_wbgt_c):.2f} C WBGT")
    print(f"  meaningful relief     {plan.people_with_meaningful_relief:,.0f} people "
          f"(>= 0.5 C WBGT)")
    print(f"  out of extreme band   {plan.people_moved_below_extreme:,.0f} people")
    print()
    print(f"  Top {min(args.top, len(plan.items))} interventions by benefit per unit cost")
    print(f"  {'-' * 62}")
    for i, item in enumerate(plan.items[: args.top], 1):
        print(
            f"  {i:2d}. {item.intervention_label:<26} "
            f"{item.wbgt_before_c:5.1f} -> {item.wbgt_after_c:5.1f} C  "
            f"{item.exposed_pop:7,.0f} people  "
            f"{cur} {item.cost_local:>11,.0f}"
        )
    print()

    mix: dict[str, int] = {}
    for item in plan.items:
        mix[item.intervention_label] = mix.get(item.intervention_label, 0) + 1
    print("  Portfolio mix")
    for label, n in sorted(mix.items(), key=lambda kv: -kv[1]):
        print(f"    {label:<28} {n:4d} cells")
    print()

    if args.curve:
        print("  Marginal return on budget")
        print(f"  {'-' * 62}")
        steps = [args.budget * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)]
        for row in optimize.marginal_curve(art.candidates, art.hexes, art.city, steps):
            print(
                f"    {cur} {row['budget_local']:>13,.0f}  ->  "
                f"{row['cells']:4d} cells, "
                f"{row['person_degrees']:>12,.0f} person-degrees"
            )
        print()

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("umbra.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_cities(_: argparse.Namespace) -> int:
    print()
    for key, city in sorted(CITIES.items()):
        mark = "*" if key == DEFAULT_CITY else " "
        print(f"  {mark} {key:<12} {city.name}, {city.country:<22} {city.date_range}")
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="umbra", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--city", default=DEFAULT_CITY, help="city key")
    common.add_argument(
        "--satellite",
        action="store_true",
        help="acquire real imagery from STAC instead of the synthetic surface",
    )
    common.add_argument("--grid", type=int, default=220, help="synthetic grid size")

    r = sub.add_parser("run", parents=[common], help="run the pipeline and report")
    r.set_defaults(func=cmd_run)

    pl = sub.add_parser("plan", parents=[common], help="build a costed cooling plan")
    pl.add_argument("--budget", type=float, default=40_000_000, help="budget in local currency")
    pl.add_argument("--top", type=int, default=12)
    pl.add_argument("--curve", action="store_true", help="show marginal return on budget")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_plan)

    s = sub.add_parser("serve", help="start the API and web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    c = sub.add_parser("cities", help="list configured study areas")
    c.set_defaults(func=cmd_cities)

    args = p.parse_args(argv)
    _log(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
