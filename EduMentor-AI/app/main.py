import streamlit.web.cli as stcli
import sys

def main():
    sys.argv = [
        "streamlit",
        "run",
        "app/ui.py",
        "--server.headless=true"
    ]

    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
