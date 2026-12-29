const form = document.getElementById("prediction-form");
const button = document.getElementById("submit-button");
const label = button.innerHTML;

form.addEventListener("submit", () => {
  button.disabled = true;
  button.textContent = "Calculating...";
});

// Re-enable the button when the visitor comes back with the Back button.
window.addEventListener("pageshow", () => {
  button.disabled = false;
  button.innerHTML = label;
});
