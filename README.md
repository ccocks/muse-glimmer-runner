# Muse Glimmer run queue — always-on driver

Runs `poc/runs/foreman.py` on GitHub Actions so the two Fireworks accounts keep
training while your own machine is off. One job per account, one job at a time,
queue order fixed in `poc/runs/foreman.py` (`QUEUES`).

## Why this shape

- Actions caps a job at **6 h**; a Fireworks serverless session dies at ~54 min.
  The foreman already relaunches into a new run id and resumes from the last
  checkpoint (every 8 steps), so a 5 h step is simply `~6` sessions.
- **Chaining:** `cron: 0 */3 * * *` + `concurrency: group: train` (no cancel).
  A scheduled run waits in the queue while one is live and starts the instant it
  ends — no gap, no pile-up.
- **Resume across runners:** each run commits `poc/runs/*.log` and
  `poc/runs/foreman_state.json` back to the repo. The foreman reads the last
  logged step to pick the newest checkpoint ≤ that step, so a new runner picks up
  where the last one died instead of restarting a job.

## Setup (once)

1. Create a repo — **public** if you can. Public repos get unlimited Actions
   minutes; private ones bill this at ~5 h/run and blow through the free quota.
   Nothing secret lives in the repo.
2. Settings → Secrets and variables → Actions → two repository secrets:
   `FIREWORKS_TOKEN` (genlabs), `FIREWORKS_TOKEN2` (caeso-malik-cgyu96ql).
   Never commit tokens; the workflow injects them as env vars.
3. Stop any other driver first (the cloud VM foreman, a laptop run). Two drivers
   fight over each account's single training slot — they delete each other's
   sessions.
4. Push and run:

       git init -b main && git add -A
       git commit -m "training runner"
       git remote add origin git@github.com:<you>/muse-glimmer-runner.git
       git push -u origin main

   Then Actions → **train** → *Run workflow*. The cron takes over from there.

## Watch it

- Run page → **train** step log (same lines as `poc/runs/foreman.log`).
- End of every run: "last steps" summary on the run page.
- Add more work at any time by editing `QUEUES` (or appending to
  `poc/runs/queue_more.json` — consumed on the next idle poll).

## Cost / limits

- Job wall clock: 355 min max, training step 295 min, leaving room for install.
- Data: corpora are committed gzipped (~75 MB) and unzipped inside the job.
- The persist step runs `if: always()`; a timed-out job still saves its progress.
