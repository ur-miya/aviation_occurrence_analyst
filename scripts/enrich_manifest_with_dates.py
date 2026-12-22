import pandas as pd
from pathlib import Path

SOURCE_CSV = Path("data/final_reports_2016-23_cons_2024-12-24.csv")
MANIFEST = Path("data/manifest.csv")
OUTPUT = Path("data/manifest_with_dates.csv")

SOURCE_COLS = [
    "NtsbNo",
    "EventDate",
    "OriginalPublishedDate",
    "DocketOriginalPublishedDate",
    "ReportType",
    "MostRecentReportType",
    "ReportStatus",
]


def main():
    src = pd.read_csv(
        SOURCE_CSV,
        sep=";",
        usecols=SOURCE_COLS,
        encoding="utf-8-sig",
        low_memory=False,
    )

    if src["NtsbNo"].duplicated().any():
        n_dup = int(src["NtsbNo"].duplicated().sum())
        print(f"WARNING: {n_dup} duplicate NtsbNo in source; keeping first")
        src = src.drop_duplicates("NtsbNo", keep="first")

    for col in ("EventDate", "OriginalPublishedDate", "DocketOriginalPublishedDate"):
        src[col] = pd.to_datetime(src[col], utc=True, errors="coerce")

    manifest = pd.read_csv(MANIFEST)
    n_manifest = len(manifest)

    merged = manifest.merge(
        src[[
            "NtsbNo",
            "OriginalPublishedDate",
            "DocketOriginalPublishedDate",
            "ReportType",
            "MostRecentReportType",
            "ReportStatus",
        ]],
        on="NtsbNo",
        how="left",
        indicator=True,
    )

    n_matched = int((merged["_merge"] == "both").sum())
    n_missing_pub = int(merged["OriginalPublishedDate"].isna().sum())

    print(f"manifest rows:        {n_manifest}")
    print(f"matched to source:    {n_matched}")
    print(f"missing publication:  {n_missing_pub}")

    # publication_date >= event_date
    ev = pd.to_datetime(merged["EventDate"], utc=True, errors="coerce")
    pub = merged["OriginalPublishedDate"]
    bad = merged[pub.notna() & ev.notna() & (pub < ev)]
    print(f"reports with pub_date < event_date: {len(bad)}")
    if len(bad):
        print(bad[["NtsbNo", "EventDate", "OriginalPublishedDate"]].head(20).to_string())

    # docket_date <= publication_date
    dock = merged["DocketOriginalPublishedDate"]
    bad2 = merged[pub.notna() & dock.notna() & (dock > pub)]
    print(f"reports with docket_date > publication_date: {len(bad2)}")
    if len(bad2):
        print(bad2[["NtsbNo", "DocketOriginalPublishedDate", "OriginalPublishedDate"]].head(20).to_string())

    out = merged.drop(columns=["_merge"]).rename(columns={
        "OriginalPublishedDate": "publication_date",
        "DocketOriginalPublishedDate": "docket_publication_date",
        "ReportType": "report_type",
        "MostRecentReportType": "most_recent_report_type",
        "ReportStatus": "report_status",
    })
    out["publication_date"] = out["publication_date"].dt.strftime("%Y-%m-%d")
    out["docket_publication_date"] = out["docket_publication_date"].dt.strftime("%Y-%m-%d")

    out.to_csv(OUTPUT, index=False)
    print(f"\nwritten: {OUTPUT}")

    dist = out["publication_date"].dropna().str[:4].value_counts().sort_index()
    print("\npublication_year distribution (manifest subset):")
    print(dist.to_string())

    # Sanity on the two reports of interest
    check = out[out["NtsbNo"].isin(["CEN16LA297", "ERA18LA259"])]
    if len(check):
        print("\nCEN16LA297 / ERA18LA259:")
        cols_show = [c for c in ["NtsbNo", "EventDate", "publication_date",
                                 "docket_publication_date", "report_type"] if c in check.columns]
        print(check[cols_show].to_string())


if __name__ == "__main__":
    main()