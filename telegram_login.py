#!/usr/bin/env python3
"""One-time Telegram login for ./talk --tools telegram.

1. Open https://my.telegram.org → "API development tools" and create an app
   (any name). Note its api_id and api_hash.
2. Run ./telegram-login and enter them, then your phone number, the code
   Telegram sends you, and your 2FA password if you have one.

The login is stored in ~/.config/local-voice-talk/ (only readable by you).
It gives full access to your Telegram account, so keep it private;
./talk only ever reads with it. Log out with --logout, or end the session
in Telegram under Settings → Devices.
"""

import argparse
import asyncio
import getpass
import sys

import messengers


def normalize_phone(raw: str) -> str | None:
    """'+49 151 234-5678' -> '+491512345678'; None unless in + format."""
    raw = raw.replace("(0)", "")          # "+49 (0)151 ..." style
    digits = "".join(ch for ch in raw if ch.isdigit())
    if not raw.strip().startswith("+") or not 7 <= len(digits) <= 15:
        return None
    return "+" + digits


def ask_phone() -> str:
    while True:
        phone = normalize_phone(input("Phone number with country code "
                                      "(e.g. +49 151 2345678): "))
        if phone:
            print("Telegram sends the code as a message in your Telegram app "
                  "(phone, Mac or web), not usually by SMS.")
            return phone
        print("Please start with + and your country code, without the "
              "leading 0 (0151 ... becomes +49 151 ...).")


async def login() -> None:
    try:
        messengers.telegram_credentials()
    except messengers.MessengerError:
        print("Create an app at https://my.telegram.org (API development tools).")
        api_id = int(input("api_id: ").strip())
        api_hash = getpass.getpass("api_hash (hidden): ").strip()
        messengers.save_telegram_credentials(api_id, api_hash)
    client = messengers.telegram_client()
    await client.start(phone=ask_phone,
                       password=lambda: getpass.getpass("2FA password (hidden): "))
    me = await client.get_me()
    print(f"Logged in as {me.first_name}. ./talk --tools telegram can now read "
          "your chats.")
    await client.disconnect()
    for path in messengers.CONFIG_DIR.glob("telegram*"):
        path.chmod(0o600)


async def logout() -> None:
    client = messengers.telegram_client()
    await client.connect()
    if await client.is_user_authorized():
        await client.log_out()
    await client.disconnect()
    print("Logged out.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logout", action="store_true",
                        help="end the Telegram session used by ./talk")
    args = parser.parse_args()
    asyncio.run(logout() if args.logout else login())
    return 0


if __name__ == "__main__":
    sys.exit(main())
