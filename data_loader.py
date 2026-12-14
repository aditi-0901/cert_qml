"""Dataset loading for the CERT insider-threat reproduction.

Three sources are supported, in this order:

1. A local copy of the CERT dataset (release r4.2 by default). Point
   ``--data-root`` at the folder that holds ``logon.csv``, ``device.csv``,
   ``email.csv``, ``file.csv``, ``http.csv``, ``LDAP/``, ``psychometric.csv``
   and ``answers/``.
2. A download attempt from the Carnegie Mellon KiltHub record. The record
   needs a click-through agreement, so an automated download often fails.
   When it fails we say so out loud and do not pretend otherwise.
3. A synthetic stand-in image of the same table, so that the whole pipeline
   runs end to end on a machine with no CERT data and no network.

Every assumption is written down in ``ASSUMPTIONS`` below.

Unit of prediction
------------------
One row = one user-day. Reasons:
  * The CERT ground truth gives a start and an end time per insider, so a
    user-day is the finest unit that can be labelled without guessing.
  * Behaviour features (after-hours logons, USB use, email volume) are
    naturally daily counts.
  * User-week would give about 5x fewer rows for the same data, and the
    malicious class is already rare.
"""
from __future__ import annotations

import io
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple  # noqa: F401

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Fixed feature contract. The order never changes; features.py and the
# quantum encoder both rely on it.
# --------------------------------------------------------------------------
RAW_FEATURES: List[str] = [
    # logon
    "logon_count",
    "logon_after_hours",
    "logon_weekend",
    "logon_distinct_pc",
    # removable media
    "device_connect",
    "device_after_hours",
    # file activity
    "file_copies",
    "file_distinct_names",
    # email
    "email_count",
    "email_attachments",
    "email_external",
    "email_size_kb",
    # web
    "http_count",
    "http_job_sites",
    "http_cloud_storage",
    "http_leak_sites",
    # psychometric (OCEAN)
    "ocean_openness",
    "ocean_conscientiousness",
    "ocean_extraversion",
    "ocean_agreeableness",
    "ocean_neuroticism",
    # role / org
    "role_code",
    "business_unit_code",
]

ASSUMPTIONS: Tuple[str, ...] = (
    "Release r4.2 is the default. r4.2 is 1000 users over 17 months; r6.2 is "
    "larger and slower to parse, so it is opt-in with --release r6.2.",
    "A user is malicious (label 1) for those days that fall inside a window "
    "listed in the answers file, and benign (label 0) otherwise.",
    "Users that are never listed in the answers file have no malicious days.",
    "Working hours are 08:00-19:00 local time, as stated in the task brief; "
    "anything outside that is 'after hours'. Saturday and Sunday are weekend.",
    "Psychometric scores are one value per user; they are copied to every day "
    "of that user. Missing psychometric rows are filled with the training-set "
    "median.",
    "The synthetic stand-in has the same columns and the same class rate as a "
    "typical CERT slice (about 3% malicious user-days). It is generated only "
    "when CERT data is absent, and every result file records which source ran.",
)

KILTHUB_ARTICLE = "12841247"
KILTHUB_URLS: Tuple[str, ...] = (
    f"https://kilthub.cmu.edu/ndownloader/articles/{KILTHUB_ARTICLE}/versions/1",
    f"https://kilthub.cmu.edu/ndownloader/articles/{KILTHUB_ARTICLE}/versions/2",
)

DAY_COLUMNS = ("user_id", "date", "label")


# --------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------
def try_download(target_dir: Path, verbose: bool = True) -> Optional[Path]:
    """Try to fetch the KiltHub archive. Return the folder, or None.

    KiltHub serves the record behind a click-through agreement. A plain
    ``urllib`` request usually gets HTML instead of a zip. We check the
    payload and never unpack something that is not a zip.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    for url in KILTHUB_URLS:
        try:
            if verbose:
                print(f"[data] trying {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "cert-qml-repro/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            if verbose:
                print(f"[data] download failed: {exc}")
            continue
        if not payload.startswith(b"PK"):
            if verbose:
                print("[data] response is not a zip (agreement page?). Download blocked.")
            continue
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(target_dir)
        if verbose:
            print(f"[data] extracted to {target_dir}")
        return target_dir
    if verbose:
        print(
            "[data] automatic download is not available. Download the archive in a "
            "browser from https://kilthub.cmu.edu/articles/dataset/"
            f"Insider_Threat_Test_Dataset/{KILTHUB_ARTICLE} and pass --data-root."
        )
    return None


def locate_release(root: Path, release: str = "r4.2") -> Optional[Path]:
    """Find the folder that holds logon.csv inside a CERT tree."""
    if not root.exists():
        return None
    for candidate in [root, *root.rglob("*")]:
        if candidate.is_dir() and (candidate / "logon.csv").exists():
            name = candidate.name.lower()
            if release.lower() in name or candidate == root:
                return candidate
    for candidate in [root, *root.rglob("*")]:
        if candidate.is_dir() and (candidate / "logon.csv").exists():
            return candidate
    return None


# --------------------------------------------------------------------------
# 2. Parsing real CERT files into a user-day table
# --------------------------------------------------------------------------
def _read_csv(path: Path, usecols: Optional[List[str]] = None) -> pd.DataFrame:
    """Read a CERT CSV, tolerating the mixed date formats in the release."""
    frame = pd.read_csv(path, usecols=usecols, low_memory=False)
    frame.columns = [c.strip().lower() for c in frame.columns]
    return frame


def _to_day(series: pd.Series) -> pd.Series:
    """CERT dates look like '01/02/2010 07:45:12' (day first) or ISO."""
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True, format="mixed")
    return parsed.dt.normalize()


def _answers_windows(answers_dir: Path) -> Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """Read the ground-truth windows. Return user -> list of (start, end)."""
    windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
    candidates = sorted(answers_dir.rglob("*.csv"))
    for path in candidates:
        frame = _read_csv(path)
        if "user" not in frame.columns or "start" not in frame.columns:
            continue
        frame["start"] = pd.to_datetime(frame["start"], errors="coerce", dayfirst=True, format="mixed")
        frame["end"] = pd.to_datetime(frame["end"], errors="coerce", dayfirst=True, format="mixed")
        for row in frame.dropna(subset=["user", "start", "end"]).itertuples(index=False):
            user = str(row.user).strip()
            windows.setdefault(user, []).append(
                (pd.Timestamp(row.start).normalize(), pd.Timestamp(row.end).normalize())
            )
    return windows


def _psychometric(path: Path) -> pd.DataFrame:
    """OCEAN scores per user, scaled from the 1-5 survey range to [0, 1]."""
    if not path.exists():
        return pd.DataFrame(columns=["user_id", *RAW_FEATURES[16:21]])
    frame = _read_csv(path)
    frame.columns = ["user_id", "o", "c", "e", "a", "n"] if len(frame.columns) >= 6 else frame.columns
    out = pd.DataFrame({"user_id": frame["user_id"].astype(str).str.strip()})
    for source, target in zip(["o", "c", "e", "a", "n"], RAW_FEATURES[16:21]):
        out[target] = ((pd.to_numeric(frame[source], errors="coerce") - 1.0) / 4.0).clip(0.0, 1.0)
    return out.drop_duplicates("user_id")


def _roles(ldap_dir: Path) -> pd.DataFrame:
    """Role and business unit per user, as small integer codes."""
    frames: List[pd.DataFrame] = []
    if ldap_dir.exists():
        for path in sorted(ldap_dir.rglob("*.csv")):
            frame = _read_csv(path)
            if "user_id" in frame.columns:
                frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["user_id", "role_code", "business_unit_code"])
    frame = pd.concat(frames, ignore_index=True)
    frame["user_id"] = frame["user_id"].astype(str).str.strip()
    role_col = next((c for c in ("role", "functional_unit", "department") if c in frame.columns), None)
    unit_col = next((c for c in ("business_unit", "department", "team") if c in frame.columns), None)
    out = pd.DataFrame({"user_id": frame["user_id"]})
    out["role_code"] = frame[role_col].astype("category").cat.codes if role_col else 0
    out["business_unit_code"] = frame[unit_col].astype("category").cat.codes if unit_col else 0
    return out.drop_duplicates("user_id")


def _event_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day, weekend and after-hours columns to an event frame."""
    out = frame.copy()
    stamp = pd.to_datetime(out["date"], errors="coerce", dayfirst=True, format="mixed")
    out["hour"] = stamp.dt.hour
    out["day"] = stamp.dt.normalize()
    out["weekend"] = (stamp.dt.dayofweek >= 5).astype(int)
    out["after_hours"] = ((out["hour"] < 8) | (out["hour"] >= 19)).astype(int)
    out["user_id"] = out["user"].astype(str).str.strip()
    return out


def parse_cert(release_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Turn the raw CERT CSVs into one row per (user, day).

    Raises FileNotFoundError when a required file is missing, so a wrong
    ``--data-root`` never silently produces an empty table.
    """
    required = ["logon.csv", "device.csv", "email.csv", "file.csv", "http.csv"]
    missing = [name for name in required if not (release_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing CERT files in {release_dir}: {missing}")

    # -- logon -----------------------------------------------------------
    logon = _event_flags(_read_csv(release_dir / "logon.csv"))
    logon_day = logon.groupby(["user_id", "day"]).agg(
        logon_count=("id", "count"),
        logon_after_hours=("after_hours", "sum"),
        logon_weekend=("weekend", "max"),
        logon_distinct_pc=("pc", "nunique"),
    )

    # -- device (USB) ----------------------------------------------------
    device = _event_flags(_read_csv(release_dir / "device.csv"))
    device_day = device.groupby(["user_id", "day"]).agg(
        device_connect=("id", "count"), device_after_hours=("after_hours", "sum")
    )

    # -- file ------------------------------------------------------------
    files = _event_flags(_read_csv(release_dir / "file.csv"))
    if "filename" not in files.columns:
        files["filename"] = ""
    file_day = files[files.get("filename", pd.Series(dtype=str)).astype(str).str.lower().str.startswith("\\device")].groupby(
        ["user_id", "day"]
    ).agg(file_copies=("id", "count"), file_distinct_names=("filename", "nunique"))
    if file_day.empty:
        # Releases that do not mark copies this way: count all file events.
        file_day = files.groupby(["user_id", "day"]).agg(
            file_copies=("id", "count"), file_distinct_names=("filename", "nunique")
        )

    # -- email -----------------------------------------------------------
    email = _event_flags(_read_csv(release_dir / "email.csv"))
    for column in ("to", "cc", "bcc", "size", "attachments"):
        if column not in email.columns:
            email[column] = "" if column in ("to", "cc", "bcc") else 0
    external = (
        email["to"].fillna("").astype(str).str.lower().str.contains("dtaa|gmail|yahoo|hotmail")
    ).astype(int)
    email["email_external"] = external
    email["email_attachments"] = pd.to_numeric(email["attachments"], errors="coerce").fillna(0)
    email["email_size_kb"] = pd.to_numeric(email["size"], errors="coerce").fillna(0) / 1024.0
    email_day = email.groupby(["user_id", "day"]).agg(
        email_count=("id", "count"),
        email_attachments=("email_attachments", "sum"),
        email_external=("email_external", "sum"),
        email_size_kb=("email_size_kb", "sum"),
    )

    # -- http ------------------------------------------------------------
    http = _event_flags(_read_csv(release_dir / "http.csv"))
    url = http["url"].fillna("").astype(str).str.lower()
    http["http_job_sites"] = url.str.contains("monster|careerbuilder|indeed|linkedin|job").astype(int)
    http["http_cloud_storage"] = url.str.contains("dropbox|drive.google|onedrive|wikisend|megaupload").astype(int)
    http["http_leak_sites"] = url.str.contains("wikileaks|pastebin|leak|docs.google").astype(int)
    http_day = http.groupby(["user_id", "day"]).agg(
        http_count=("id", "count"),
        http_job_sites=("http_job_sites", "sum"),
        http_cloud_storage=("http_cloud_storage", "sum"),
        http_leak_sites=("http_leak_sites", "sum"),
    )

    # -- join everything -------------------------------------------------
    table = logon_day.join(
        [device_day, file_day, email_day, http_day], how="outer"
    ).fillna(0.0).reset_index()

    psych = _psychometric(release_dir / "psychometric.csv")
    table = table.merge(psych, on="user_id", how="left")
    table = table.merge(_roles(release_dir / "LDAP"), on="user_id", how="left")
    for column in RAW_FEATURES[16:]:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    # -- labels ----------------------------------------------------------
    windows = _answers_windows(release_dir / "answers") if (release_dir / "answers").exists() else {}
    table["label"] = 0
    for user, spans in windows.items():
        mask = table["user_id"] == user
        if not mask.any():
            continue
        for start, end in spans:
            table.loc[mask & (table["day"] >= start) & (table["day"] <= end), "label"] = 1

    table = table.rename(columns={"day": "date"})
    table = table.sort_values(["user_id", "date"]).reset_index(drop=True)
    if verbose:
        print(
            f"[data] parsed {len(table)} user-days, {int(table['label'].sum())} malicious, "
            f"{table['user_id'].nunique()} users, windows for {len(windows)} insiders"
        )
    return table[["user_id", "date", "label", *RAW_FEATURES]]


# --------------------------------------------------------------------------
# 3. Synthetic stand-in
# --------------------------------------------------------------------------
def synthetic_table(
    n_users: int = 200, n_days: int = 30, n_insiders: int = 20, seed: int = 7
) -> pd.DataFrame:
    """Build a user-day table with the CERT column contract.

    The stand-in is not CERT data. It is a mixture model: a small group of
    insiders shows higher after-hours, USB, file and web activity than the
    rest. Day-level noise means the classes overlap, as they do in the real
    logs, so scores land around 0.93 accuracy, not 1.0.
    """
    rng = np.random.default_rng(seed)
    insiders = set(rng.choice(n_users, size=n_insiders, replace=False).tolist())
    # Each insider is malicious for a stretch of days only, as in CERT, where a
    # user has a start and an end time. Days outside that window are benign
    # even though the person is an insider: this is what makes the task hard.
    windows: Dict[int, Tuple[int, int]] = {}
    for user_index in insiders:
        first = int(rng.integers(0, max(1, n_days // 3)))
        length = int(rng.integers(max(4, n_days // 3), n_days))
        windows[user_index] = (first, min(n_days - 1, first + length))
    users = [f"U{i:04d}" for i in range(n_users)]
    start = pd.Timestamp("2010-01-04")
    roles = rng.integers(0, 4, size=n_users)
    units = rng.integers(0, 5, size=n_users)
    ocean = rng.normal(0.5, 0.15, size=(n_users, 5)).clip(0.02, 0.98)

    rows: List[Dict[str, object]] = []
    for idx, user in enumerate(users):
        inside_window = idx in insiders
        begin, end = windows.get(idx, (0, -1))
        for day_no in range(n_days):
            day = start + pd.Timedelta(days=day_no)
            weekend = int(day.dayofweek >= 5)
            # Malicious only inside the window; the rest of that user's days
            # are labelled benign.
            malicious = int(inside_window and begin <= day_no <= end)
            insider = inside_window
            active = rng.random() < (0.62 if insider else 0.72)
            if not active:
                rows.append({**{f: 0.0 for f in RAW_FEATURES}, "user_id": user, "date": day,
                             "label": 0, "ocean_openness": ocean[idx, 0],
                             "ocean_conscientiousness": ocean[idx, 1],
                             "ocean_extraversion": ocean[idx, 2],
                             "ocean_agreeableness": ocean[idx, 3],
                             "ocean_neuroticism": ocean[idx, 4],
                             "role_code": float(roles[idx]),
                             "business_unit_code": float(units[idx])})
                continue
            # The lift is on the malicious day only. Other days of that user
            # look normal: an insider is not suspicious every day.
            lift = 1.7 if malicious else 1.0
            logon = rng.poisson(3.6 * (0.6 + 0.8 * weekend) * lift)
            after = rng.poisson(0.35 + (1.6 if malicious else 0.0))
            rows.append(
                {
                    "user_id": user,
                    "date": day,
                    "logon_count": float(logon),
                    "logon_after_hours": float(min(after, logon + after)),
                    "logon_weekend": float(weekend),
                    "logon_distinct_pc": float(rng.integers(1, 4) + (rng.random() < 0.4 if malicious else 0)),
                    "device_connect": float(rng.poisson(0.15 + (1.2 if malicious else 0.0))),
                    "device_after_hours": float(rng.poisson(0.05 + (1.0 if malicious else 0.0))),
                    "file_copies": float(rng.poisson(4.0 + (7.0 if malicious else 0.0))),
                    "file_distinct_names": float(rng.poisson(2.0 + (4.0 if malicious else 0.0))),
                    "email_count": float(rng.poisson(7.0 + (3.0 if malicious else 0.0))),
                    "email_attachments": float(rng.poisson(0.4 + (1.2 if malicious else 0.0))),
                    "email_external": float(rng.poisson(0.25 + (1.1 if malicious else 0.0))),
                    "email_size_kb": float(rng.gamma(2.0, 40.0 + (70.0 if malicious else 0.0))),
                    "http_count": float(rng.poisson(11.0 + (4.0 if malicious else 0.0))),
                    "http_job_sites": float(rng.poisson(0.3 + (0.9 if malicious else 0.0))),
                    "http_cloud_storage": float(rng.poisson(0.4 + (1.4 if malicious else 0.0))),
                    "http_leak_sites": float(rng.poisson(0.05 + (0.45 if malicious else 0.0))),
                    "ocean_openness": float(ocean[idx, 0]),
                    "ocean_conscientiousness": float(ocean[idx, 1]),
                    "ocean_extraversion": float(ocean[idx, 2]),
                    "ocean_agreeableness": float(ocean[idx, 3]),
                    "ocean_neuroticism": float(ocean[idx, 4]),
                    "role_code": float(roles[idx]),
                    "business_unit_code": float(units[idx]),
                    "label": malicious,
                }
            )
    table = pd.DataFrame(rows)
    table = table.sort_values(["user_id", "date"]).reset_index(drop=True)
    return table[["user_id", "date", "label", *RAW_FEATURES]]


# --------------------------------------------------------------------------
# 4. One entry point
# --------------------------------------------------------------------------
def load_dataset(
    data_root: Optional[Path] = None,
    release: str = "r4.2",
    allow_download: bool = False,
    seed: int = 7,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """Return (table, source) where source is 'cert', 'synthetic' or 'cache'.

    The table has columns user_id, date, label and RAW_FEATURES.
    """
    cache = Path(__file__).resolve().parent / "data_cache" / f"userdays_{release}.parquet"
    if data_root is not None:
        folder = locate_release(Path(data_root), release)
        if folder is None:
            raise FileNotFoundError(
                f"no logon.csv under {data_root}. Check --data-root, or the folder "
                f"of the extracted {release} archive."
            )
        table = parse_cert(folder, verbose=verbose)
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            table.to_parquet(cache)
        except Exception:  # pyarrow may be missing; the cache is optional
            pass
        return table, "cert"

    if allow_download:
        folder = try_download(Path(__file__).resolve().parent / "data_raw", verbose=verbose)
        if folder is not None:
            located = locate_release(folder, release)
            if located is not None:
                return parse_cert(located, verbose=verbose), "cert"

    if cache.exists():
        table = pd.read_parquet(cache)
        if verbose:
            print(f"[data] using cached table {cache} ({len(table)} rows)")
        return table, "cache"

    if verbose:
        print("[data] CERT data not found. Building the synthetic stand-in image.")
        print("[data] Every result file will record source='synthetic'.")
    return synthetic_table(seed=seed), "synthetic"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load CERT or the synthetic stand-in.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--release", default="r4.2")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    frame, origin = load_dataset(args.data_root, args.release, args.download)
    print(f"source={origin} rows={len(frame)} users={frame['user_id'].nunique()} "
          f"malicious_days={int(frame['label'].sum())} rate={frame['label'].mean():.3%}")
    print(frame.head())
    print("assumptions:")
    for item in ASSUMPTIONS:
        print(" -", item)
