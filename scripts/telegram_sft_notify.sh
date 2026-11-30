#!/bin/bash
# Telegram notification when the Gruenau SFT pilot (fine-tuning + eval) completes.
# Needs: TELEGRAM_BOT_TOKEN (from @BotFather) and TELEGRAM_CHAT_ID (from @userinfobot
# or your first message to the bot). Export both or fill them in below, then run
# from the Mac:  nohup bash scripts/telegram_sft_notify.sh > /tmp/tg_notify.log 2>&1 &
# Sends: training/eval completion + C1 / C1+C2b / Micro of the fine-tuned model
# vs the best run on the same subset. Exits after one message.
set -u

TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-}"
TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:-}"
GRUENAU="bekerlen@gruenau9.informatik.hu-berlin.de"
L="/vol/tmp/bekerlen/BiodiversityExtraction/sft/sft_full.log"
M="/vol/tmp/bekerlen/BiodiversityExtraction/sft/code/outputs/ft_eval/metrics.json"

if [ -z "$TELEGRAM_BOT_TOKEN" ] || [ -z "$TELEGRAM_CHAT_ID" ]; then
  echo "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID fehlen — abbrechen."
  exit 1
fi

send() {
  curl -s -m 20 "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
    -d chat_id="$TELEGRAM_CHAT_ID" -d text="$1" > /dev/null
}

send "SFT-Watcher aktiv: ich melde mich, wenn das Fine-Tuning-Pilot (50 Train-Papers + Eval auf 25 Dev) auf gruenau9 durch ist."

while true; do
  done_line=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$GRUENAU" "grep -c 'GRUENAU FULL FT DONE' $L 2>/dev/null" 2>/dev/null)
  if [ "${done_line:-0}" -ge 1 ]; then
    msg=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$GRUENAU" "python3 -c \"
import json
m = json.load(open('$M'))
ft, best = m['finetuned'], m.get('best_run_same_subset')
fails = m.get('n_json_failures')
msg = 'SFT-Pilot abgeschlossen ✓\n'
msg += 'Fine-tuned 7B auf 25 Dev-Papern:\n'
msg += 'C1 %.4f | C1+C2b %.4f | Micro %.4f\n' % (ft['c1_macro_f1'], ft['c2b_macro_f1'], ft['micro_f1'])
if best:
    msg += 'Bestlauf (Vergleich): C1 %.4f | C2b %.4f | Micro %.4f\n' % (best['c1_macro_f1'], best['c2b_macro_f1'], best['micro_f1'])
msg += 'JSON-Failures: %s\n' % fails
print(msg)
\"" 2>/dev/null)
    if [ -n "$msg" ]; then
      send "$msg"
      echo "$msg"
      exit 0
    fi
    # metrics missing although done -> report the failure mode
    send "SFT-Pilot: DONE-Marker gesehen, aber metrics.json fehlt/fehlerhaft — log auf gruenau prüfen (sft_pilot_setup.log)."
    exit 1
  fi
  sleep 120
done
