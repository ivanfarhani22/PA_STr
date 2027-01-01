/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app/static/**/*.html",
    "./app/static/**/*.js",
    "./app/static/modules/**/*.js"
  ],
  theme: {
    extend: {
      colors: {
        teal: {
          DEFAULT: '#056b70',
          focus: '#04565a',
        },
        brand: '#056b70',
      },
    },
  },
  plugins: [require("daisyui")],
  daisyui: {
    themes: [
      {
        runready: {
          "primary": "#056b70",
          "primary-focus": "#04565a",
          "primary-content": "#ffffff",
          "secondary": "#334b5c",
          "accent": "#a44916",
          "neutral": "#263f50",
          "base-100": "#ffffff",
          "base-200": "#f8fafc",
          "base-300": "#e2e8f0",
          "base-content": "#102a43",
          "info": "#087e83",
          "success": "#16827f",
          "warning": "#a44916",
          "error": "#762f39",
        },
      },
    ],
  },
};
