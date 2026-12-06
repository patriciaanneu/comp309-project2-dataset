const form = document.getElementById("predictionForm");
const predictButton = document.getElementById("predictButton");
const resultSection = document.getElementById("resultSection");
const emptyState = document.getElementById("emptyState");
const statusMessage = document.getElementById("statusMessage");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    const formData = new FormData(form);
    const record = Object.fromEntries(formData.entries());

    const numericFields = [
        "OCCURRENCE_TIME",
        "REPORTED_TIME",
        "OCCURRENCE_MONTH",
        "OCCURRENCE_DAY",
        "REPORTED_MONTH",
        "REPORTED_DAY"
    ];

    numericFields.forEach(field => {
        record[field] = Number(record[field]);
    });

    predictButton.disabled = true;
    resultSection.hidden = true;
    emptyState.hidden = true;
    statusMessage.textContent = "Processing prediction...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify([record])
        });

        if (!response.ok) {
            throw new Error("API request failed");
        }

        const data = await response.json();
        const prediction = JSON.parse(data.prediction)[0];
        const score = data.probability_of_arrest[0];

        if (![0, 1].includes(prediction) ||
            !Number.isFinite(score) || score < 0 || score > 1) {
            throw new Error("Invalid prediction response");
        }

        const percentage = (score * 100).toFixed(1);

        document.getElementById("predictionResult").textContent =
            prediction === 1 ? "Arrest Predicted" : "No Arrest Predicted";

        document.getElementById("probabilityResult").textContent =
            percentage + "%";

        document.getElementById("progressFill").style.width =
            percentage + "%";

        resultSection.hidden = false;
        statusMessage.textContent = "";

    } catch (error) {
        statusMessage.textContent =
            "Unable to get a prediction. Please try again.";

        emptyState.hidden = false;

    } finally {
        predictButton.disabled = false;
    }
});
const sampleButton = document.getElementById("sampleButton");

sampleButton.addEventListener("click", function () {
    const sample = {
        PRIMARY_OFFENCE: "Assault",
        LOCATION_TYPE: "Streets/Roadways/Highway",
        DIVISION: "D11",
        NEIGHBOURHOOD_158: "Annex (95)",
        NEIGHBOURHOOD_140: "Annex (95)",
        MENTAL_OR_PHYSICAL_DISABILITY: "No",
        RACE_BIAS: "Unknown",
        ETHNICITY_BIAS: "Arab",
        LANGUAGE_BIAS: "Unknown",
        RELIGION_BIAS: "Unknown",
        SEXUAL_ORIENTATION_BIAS: "Unknown",
        GENDER_BIAS: "Unknown",
        MULTIPLE_BIAS: "No",
        OCCURRENCE_TIME: 840,
        OCCURRENCE_MONTH: 5,
        OCCURRENCE_DAY: 3,
        REPORTED_TIME: 900,
        REPORTED_MONTH: 5,
        REPORTED_DAY: 3
    };

    Object.entries(sample).forEach(([name, value]) => {
        document.getElementById(name).value = value;
    });

    clearResults();

    statusMessage.textContent =
        "Hypothetical sample loaded successfully.";
});

function clearResults() {
    resultSection.hidden = true;
    emptyState.hidden = false;
    statusMessage.textContent = "";
    document.getElementById("progressFill").style.width = "0%";
}

form.addEventListener("reset", clearResults);
form.addEventListener("input", clearResults);