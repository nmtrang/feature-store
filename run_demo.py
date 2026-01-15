"""
Quick launcher for ML Platform demo.
Generates demo data and starts the Streamlit app.
"""
import subprocess
import sys
from pathlib import Path


def main():
    print("=" * 60)
    print("  ML Platform - Demo Mode Launcher")
    print("=" * 60)
    print()

    # Check if demo data exists
    demo_dir = Path("demo_data")

    if not demo_dir.exists() or not list(demo_dir.glob("*.parquet")):
        print("📊 Generating demo data...")
        print("-" * 60)

        result = subprocess.run(
            [sys.executable, "scripts/generate_demo_data.py"],
            capture_output=False
        )

        if result.returncode != 0:
            print("\n❌ Error generating demo data!")
            return 1

        print()
    else:
        print("✅ Demo data already exists")
        regenerate = input("\nRegenerate demo data? (y/N): ").strip().lower()

        if regenerate == 'y':
            print("\n📊 Regenerating demo data...")
            result = subprocess.run(
                [sys.executable, "scripts/generate_demo_data.py"],
                capture_output=False
            )

            if result.returncode != 0:
                print("\n❌ Error generating demo data!")
                return 1

    print()
    print("=" * 60)
    print("  Starting Streamlit Dashboard...")
    print("=" * 60)
    print()
    print("💡 Tip: Press Ctrl+C to stop the server")
    print()

    # Start Streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        sys.exit(0)
