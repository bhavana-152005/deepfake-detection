function previewImage() {
    const file = document.getElementById("imageInput").files[0];
    const preview = document.getElementById("preview");
    if (!file) return;

    const reader = new FileReader();
    reader.onload = e => {
        preview.src = e.target.result;
        preview.style.display = "block"; // Override the CSS hide
    };
    reader.readAsDataURL(file);
}

function uploadImage() {
    const fileInput = document.getElementById("imageInput");
    if (!fileInput.files.length) return alert("Upload an image first!");

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    document.getElementById("result").innerHTML = "Analyzing Patterns...";

    fetch("/predict", { method: "POST", body: formData })
        .then(res => res.json())
        .then(data => {
            if (data.error) throw new Error(data.error);

            // Update Text
            const color = data.prediction === "REAL" ? "#28a745" : "#dc3545";
            document.getElementById("result").innerHTML = `
                <h2 style="color:${color}">${data.prediction}</h2>
                <p>Confidence: ${(data.confidence * 100).toFixed(2)}% | Class: ${data.class}</p>
            `;

            // Update and Show Images
            const visuals = ["originalImage", "faceImage", "gradcam"];
            const paths = [data.original_image, data.face_image, data.gradcam_image];

            document.getElementById("visuals").style.display = "block";

            visuals.forEach((id, i) => {
                const img = document.getElementById(id);
                img.src = paths[i] + "?t=" + Date.now(); // Cache busting
                img.style.display = "block";
            });

            document.getElementById("explanation").innerHTML = `
                <h3>Expert Forensic Analysis</h3>
                <p>${data.explanation}</p>
            `;
        })
        .catch(err => {
            document.getElementById("result").innerHTML = `<span style="color:red">Error: ${err.message}</span>`;
        });
}