document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput');
    const imagePreview = document.getElementById('imagePreview');
    const previewImg = document.getElementById('previewImg');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const fileDimensions = document.getElementById('fileDimensions');
    const removeBtn = document.getElementById('removeImage');

    fileInput.addEventListener('change', () => {
        const file = fileInput.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = e => {
            previewImg.src = e.target.result;
            imagePreview.style.display = 'block';
        };
        reader.readAsDataURL(file);

        fileName.textContent = `Tên file: ${file.name}`;
        fileSize.textContent = `Kích thước: ${(file.size / 1024).toFixed(2)} KB`;

        const img = new Image();
        img.src = URL.createObjectURL(file);
        img.onload = () => {
            fileDimensions.textContent = `Kích thước ảnh: ${img.width} x ${img.height}`;
            URL.revokeObjectURL(img.src);
        };
    });

    removeBtn.addEventListener('click', () => {
        previewImg.src = '';
        fileInput.value = '';
        imagePreview.style.display = 'none';
        fileName.textContent = '';
        fileSize.textContent = '';
        fileDimensions.textContent = '';
    });
});
