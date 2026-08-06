"""
authentication
===============
Self-contained login / session / role-access module for the Credit
Risk Analysis System dashboard.

Nothing in this package imports from, or is imported by, the ML /
prediction code in dashboard/app.py's main body — the only touch
point is the small guard block near the top of app.py that calls
`auth.init()`, `auth.is_authenticated()`, etc.
"""
