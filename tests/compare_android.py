from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]


def compare(app):
    count = 0
    for track, variant, package, asset_folder, expected in [
        ("url", "main", "e8", "e8", 5),
        ("sms", "debug", "sms", "sms124", 3),
    ]:
        android = app / "core/ml/src" / variant
        local = root / track / "deployment"
        classes = list((android / "java/com/securex/core/ml" / package).glob("*.java"))
        if len(classes) != expected:
            raise ValueError(f"Unexpected {track} source set in {android}")
        for source in classes:
            if source.read_text("utf8") != (local / source.name).read_text("utf8"):
                raise ValueError(f"Java source mismatch in {source.name}")
            count += 1
        assets = android / "assets" / asset_folder
        names = {p.name for p in assets.iterdir()}
        if names != {p.name for p in (local / "assets").iterdir()}:
            raise ValueError(f"Unexpected {track} asset inventory")
        for name in names:
            if (assets / name).read_bytes() != (local / "assets" / name).read_bytes():
                raise ValueError(f"Asset mismatch in {name}")
            count += 1
    print(f"Matched {count} shared Android source and asset files.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tests/compare_android.py PATH_TO_APP")
    compare(Path(sys.argv[1]))
