# SMC Bot — VPS Deployment Guide (systemd)

## Linux VPS systemd service (recommended)

Create `/etc/systemd/system/smc_bot.service`:

```ini
[Unit]
Description=SMC Trading Bot
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/SMC_Trading_Bot
ExecStart=/usr/bin/python3 watchdog.py --script "python3 core/main.py --strategy ema_adx"
Restart=always
RestartSec=30
StandardOutput=append:/home/ubuntu/SMC_Trading_Bot/logs/bot.log
StandardError=append:/home/ubuntu/SMC_Trading_Bot/logs/bot_error.log
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable smc_bot
sudo systemctl start smc_bot
sudo systemctl status smc_bot
```

## Monthly ML retrain cron job

```bash
# Edit crontab: crontab -e
# Run every 1st of month at 02:00 UTC
0 2 1 * * cd /home/ubuntu/SMC_Trading_Bot && python3 ml_retrain.py --file data/xauusd_2004_2024_5m.csv --folds 8 >> logs/retrain.log 2>&1
```

## Weekly HMM retrain

```bash
# Every Sunday at 03:00 UTC
0 3 * * 0 cd /home/ubuntu/SMC_Trading_Bot && python3 -c "
from market_regime_hmm import HMMMarketRegimeDetector
import pandas as pd
df = pd.read_csv('data/xauusd_2004_2024_5m.csv')
df['time'] = pd.to_datetime(df['time'])
model = HMMMarketRegimeDetector(n_states=4)
model.fit(df)
model.save('models/hmm_regime_retrained.pkl')
print('HMM retrained')
" >> logs/hmm_retrain.log 2>&1
```

## Check bot is running

```bash
sudo systemctl status smc_bot
tail -f logs/bot.log
cat watchdog_heartbeat.txt   # should be within last 60s
```
