"""Export the validated PostgreSQL snapshots for standalone CSV demonstrations."""

from utils.data_loader import DATA_DIR, TABLES, load_all_data


def main():
    """Read the three persisted tables and write their canonical CSV snapshots."""
    frames = load_all_data("PostgreSQL")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for table, frame in zip(TABLES, frames):
        path = DATA_DIR / TABLES[table][0]
        temporary = path.with_suffix(".csv.tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        print(f"{path.name}: {len(frame):,} customers")


if __name__ == "__main__":
    main()
