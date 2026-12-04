import argparse
import datetime
import json
import pathlib

import yaml

from audit import run_audit
from bundle import build_bundle
from diff import run_diff
from report import generate_report

AGENT_DIR = pathlib.Path(__file__).parent


def load_config() -> dict:
    config_path = AGENT_DIR / "config.yaml"
    return yaml.safe_load(config_path.read_text())


def cmd_collect(config: dict) -> None:
    bundle = build_bundle(config)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M")
    run_dir = AGENT_DIR / "runs" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = run_dir / "bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False))

    print_summary(bundle, bundle_path)


def print_summary(bundle: dict, bundle_path: pathlib.Path) -> None:
    pages = bundle["pages"]
    routes = bundle["routes_probed"]

    print(f"Bundle escrito en {bundle_path}")
    print(f"Sitemap encontrado: {'si' if bundle['sitemap_found'] else 'no'}")
    print(f"Paginas recolectadas: {len(pages)}")

    print("Rutas sondeadas:")
    for route in routes:
        soft_404_tag = " [SOFT-404]" if route["soft_404"] else ""
        print(
            f"  {route['evidence_id']} {route['route']}: {route['status_chain']} "
            f"-> {route['url_final']}{soft_404_tag}"
        )

    low_word_count = [
        page for page in pages if page.get("content") and page["content"]["word_count"] < 50
    ]
    if low_word_count:
        print("Aviso: paginas con word_count < 50:")
        for page in low_word_count:
            print(f"  {page['evidence_id']} {page['url']} ({page['content']['word_count']} palabras)")
    else:
        print("Todas las paginas superan 50 palabras de contenido visible.")

    soft_404_pages = [page for page in pages if page["soft_404"]]
    if soft_404_pages:
        print("Aviso: paginas marcadas como soft-404:")
        for page in soft_404_pages:
            print(f"  {page['evidence_id']} {page['url']}")


def resolve_bundle_path(path_arg: str) -> pathlib.Path:
    path = pathlib.Path(path_arg)
    if path.is_dir():
        return path / "bundle.json"
    return path


def cmd_audit(args: argparse.Namespace) -> None:
    bundle_path = resolve_bundle_path(args.bundle)
    run_audit(bundle_path, dry_run=args.dry_run)


def cmd_report(args: argparse.Namespace) -> None:
    bundle_path = resolve_bundle_path(args.bundle)
    generate_report(bundle_path.parent)


def cmd_diff(args: argparse.Namespace) -> None:
    run_diff(args.run_actual, args.run_anterior)


def main() -> None:
    parser = argparse.ArgumentParser(prog="cli.py")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("collect", help="Recolecta evidencia del sitio y escribe runs/<fecha>/bundle.json")

    audit_parser = subparsers.add_parser(
        "audit", help="Audita un bundle.json y escribe runs/<carpeta>/findings.json"
    )
    audit_parser.add_argument("bundle", help="Ruta a bundle.json o al directorio runs/<fecha>/")
    audit_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Monta el mensaje y muestra el recuento de tokens estimado sin llamar a la API",
    )

    report_parser = subparsers.add_parser(
        "report", help="Genera runs/<carpeta>/report.md a partir de findings.json y bundle.json"
    )
    report_parser.add_argument("bundle", help="Ruta a bundle.json o al directorio runs/<fecha>/")

    diff_parser = subparsers.add_parser(
        "diff", help="Compara los findings.json de dos ejecuciones y escribe runs/<actual>/diff.md"
    )
    diff_parser.add_argument("run_actual", help="Directorio runs/<fecha> de la ejecucion actual")
    diff_parser.add_argument("run_anterior", help="Directorio runs/<fecha> de la ejecucion anterior")

    args = parser.parse_args()

    if args.command == "collect":
        config = load_config()
        cmd_collect(config)
    elif args.command == "audit":
        cmd_audit(args)
    elif args.command == "report":
        cmd_report(args)
    elif args.command == "diff":
        cmd_diff(args)
    else:
        config = load_config()
        print(config["base_url"])


if __name__ == "__main__":
    main()
