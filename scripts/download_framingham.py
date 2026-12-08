"""Download the Framingham CSV from the configured private R2 bucket."""
import os
from pathlib import Path
import boto3


def main() -> None:
    required = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit(f"Missing required environment variables: {', '.join(missing)}")
    prefix = os.getenv("R2_PREFIX", "cardiorisk-ai").strip("/")
    key = f"{prefix}/raw/framingham/framingham.csv"
    endpoint = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    client = boto3.client(
        "s3", endpoint_url=endpoint, region_name="auto",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    )
    destination = Path("data/raw/framingham/framingham.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(os.environ["R2_BUCKET"], key, str(destination))
    if destination.stat().st_size < 1000:
        raise RuntimeError("Downloaded Framingham object is unexpectedly small.")
    print(f"Downloaded Framingham data to {destination} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
