# Changelog

## v1.2 (2026-11-26)

### Features
- User accounts: registration and login, email verification, password reset with a six-digit email code, sessions that renew securely, and a show/hide password toggle.
- Optimization studies and trained models are now private to each user. You can retrain with your own hyperparameters (validated against allowed ranges) or from an optimization result, predict with your private models, and cancel a running job.
- Background job queue with a separate worker service.
- Monthly retraining with staged quality checks, plus an informative hyperparameter-optimization pass.
- Model pages report degeneration warnings and a comparison with the baseline, and the served model is now the most recent one.
- Backtest: running it requires a verified account, with a daily quota and a concurrency limit. Visitors see a real buy-and-hold example. With periodic contributions, the headline return is the internal rate of return. Added an in-sample warning, a tax disclaimer, a threshold control suited to each model type, and a reset with confirmation.
- Predictions show one point per model horizon with RMSE uncertainty bands, and out-of-sample Sharpe alongside metric explanations.
- Model selector with quality warnings.
- New landing sections, an author page and a blog with articles on walk-forward results and on silent macro data corruption.
- Legal notice, privacy and terms pages in Spanish, Galician and English.
- Search and sharing: sitemap, robots, per-page metadata, canonical links, language alternates, Open Graph images and structured data.
- Web audit agent (`agent/`): audits the site and produces a prioritized, evidence-linked backlog. Its scheduled runs are currently paused.

### Fixes
- Security: captcha on registration and login, rate limiting of login attempts, reduced account-enumeration signals, deactivated accounts blocked, and internal error details removed from API responses. The localhost CORS rule now applies only in development. Added a Content Security Policy to the API.
- Backtest accuracy: corrected annualization, contribution scheduling and handling, Kelly sizing, wash-sale accounting and selling costs in final tax liquidation. Classifiers now apply the threshold to probabilities, and features are scaled consistently in every prediction path.
- Data pipeline: repaired gaps in macroeconomic series and the direction target, added a lookback window, kept existing values when a fetch fails, added reconciliation against the source, switched the yield spread to daily data and made the news cost guard fail loudly.
- Corrected the Deflated Sharpe Ratio unit conversion and stored its inputs.
- Replaced a retired language model used for AI analysis.
- Interface: footer contrast, narrow-screen layout, date-picker limits and validation, language fallback, light theme by default and various translation fixes.

### Docs
- Added documentation for the web audit agent, with a sample audit.
- Updated privacy information to cover analytics and captcha providers.

### Infrastructure
- Backend moved to a new host; Oracle ARM files removed.
- Container base image pinned by digest, and the build is stamped with the commit.
- Added web analytics.
