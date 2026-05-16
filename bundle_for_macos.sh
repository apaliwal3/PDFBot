#!/usr/bin/env bash
set -euo pipefail

# Simple packaging helper: builds a standalone binary using pyinstaller
# Then (optionally) packages the result as a DMG using create-dmg.

APP_NAME="PDFBot"
MAIN=app.py
DIST_DIR=dist

if ! command -v pyinstaller &>/dev/null; then
  echo "pyinstaller not found. Install it first: pip install pyinstaller"
  exit 1
fi

pyinstaller --noconfirm --name "$APP_NAME" --onefile "$MAIN"

echo "Built binary at $DIST_DIR/$APP_NAME"

if command -v create-dmg &>/dev/null; then
  DMG_NAME="${APP_NAME}.dmg"
  create-dmg --volname "$APP_NAME" --window-size 600 400 --app-drop-link 400 185 "$DIST_DIR/$APP_NAME" "$DMG_NAME"
  echo "Created $DMG_NAME"
else
  echo "create-dmg not installed. Install via brew: brew install create-dmg"
fi
