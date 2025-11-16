document.addEventListener('DOMContentLoaded', () => {
    function setupZoom(imgSelector) {
        const img = document.querySelector(imgSelector);
        if (!img) return;

        // Tạo modal nếu chưa có
        let modal = document.getElementById('zoomModal');
        if (!modal) {
            modal = document.createElement('div');
            modal.id = 'zoomModal';
            modal.style.cssText = `
                display:none; position:fixed; top:0; left:0; width:100%; height:100%;
                background:rgba(0,0,0,0.7); justify-content:center; align-items:center; z-index:1000;
                overflow:hidden;
            `;
            const zoomImage = document.createElement('img');
            zoomImage.id = 'zoomImage';
            zoomImage.style.cssText = `
                max-width:90%; max-height:90%;
                transform-origin: top left;
                transition: transform 0.05s;
                user-select:none; touch-action:none; cursor: grab;
            `;
            modal.appendChild(zoomImage);
            document.body.appendChild(modal);

            // click ngoài đóng modal
            modal.addEventListener('click', e => {
                if (e.target === modal) modal.style.display = 'none';
            });
        }

        const zoomImage = document.getElementById('zoomImage');
        let scale = 1, minScale = 1, maxScale = 5;
        let translateX = 0, translateY = 0;
        let isPanning = false, startX = 0, startY = 0;

        function applyTransform() {
            zoomImage.style.transform = `translate(${translateX}px, ${translateY}px) scale(${scale})`;
        }

        img.addEventListener('click', () => {
            zoomImage.src = img.src;
            scale = 1; translateX = 0; translateY = 0;
            modal.style.display = 'flex';
            applyTransform();
        });

        // Zoom với wheel
        zoomImage.addEventListener('wheel', e => {
            e.preventDefault();
            const delta = -e.deltaY * 0.0015; // tăng độ nhạy
            const prevScale = scale;
            scale = Math.min(maxScale, Math.max(minScale, scale + delta));
            const rect = zoomImage.getBoundingClientRect();
            const offsetX = e.clientX - rect.left;
            const offsetY = e.clientY - rect.top;
            translateX -= offsetX * (scale / prevScale - 1);
            translateY -= offsetY * (scale / prevScale - 1);
            applyTransform();
        });

        // Drag ảnh
        zoomImage.addEventListener('mousedown', e => {
            isPanning = true; startX = e.clientX; startY = e.clientY; zoomImage.style.cursor = 'grabbing';
        });
        window.addEventListener('mousemove', e => {
            if (!isPanning) return;
            const dx = e.clientX - startX;
            const dy = e.clientY - startY;
            translateX += dx; translateY += dy;
            startX = e.clientX; startY = e.clientY;
            applyTransform();
        });
        window.addEventListener('mouseup', () => {
            if (isPanning) { isPanning = false; zoomImage.style.cursor = 'grab'; }
        });

        // Reset bằng double click
        zoomImage.addEventListener('dblclick', () => {
            scale = 1; translateX = 0; translateY = 0;
            applyTransform();
        });
    }

    setupZoom('.uploaded-img');
    setupZoom('#previewImg');
});
