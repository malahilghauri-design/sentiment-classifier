// Example buttons fill the text box. Probability bars take their
// width from a data attribute so the page needs no inline script
// or inline style, which keeps the content security policy strict.
document.querySelectorAll("[data-example]").forEach(function (button) {
    button.addEventListener("click", function () {
        document.getElementById("text").value = button.dataset.example;
    });
});

document.querySelectorAll(".bar-fill").forEach(function (bar) {
    bar.style.width = bar.dataset.width + "%";
});
