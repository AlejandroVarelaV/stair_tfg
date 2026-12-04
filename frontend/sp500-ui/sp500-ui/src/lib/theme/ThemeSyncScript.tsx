// Injects an inline script before React hydrates to avoid the dark/light flash.
// Reads localStorage and sets data-theme on <html> synchronously.
// Without a stored theme it falls back to light, matching the store default.
export const themeSyncScriptContent = `
  (function () {
    try {
      var raw = localStorage.getItem('stair-ui-state');
      var theme = raw ? JSON.parse(raw).state?.theme : null;
      document.documentElement.setAttribute(
        'data-theme',
        theme === 'dark' ? 'dark' : 'light'
      );
    } catch (_) {}
  })();
`;
