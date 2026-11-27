package com.retinascreen.backend.service;

import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.exception.InvalidFileException;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.Set;

@Service
public class FileValidationService {

    private static final Set<String> ALLOWED_EXTENSIONS = Set.of("jpg", "jpeg", "png", "webp");

    private final AppProperties appProperties;

    public FileValidationService(AppProperties appProperties) {
        this.appProperties = appProperties;
    }

    /**
     * Validates that the uploaded multipart file is a non-empty JPEG, PNG, or WebP image
     * within the configured size limit and returns its raw bytes.
     */
    public byte[] validateAndReadBytes(MultipartFile file) {
        if (file == null || file.isEmpty()) {
            throw new InvalidFileException("Image file is required and must not be empty.");
        }

        long maxSizeBytes = appProperties.getUpload().getMaxFileSizeBytes();
        if (file.getSize() > maxSizeBytes) {
            throw new InvalidFileException(
                    "Image file size exceeds the maximum allowed limit of "
                            + (maxSizeBytes / (1024 * 1024)) + " MB."
            );
        }

        String originalFilename = file.getOriginalFilename();
        String extension = extractExtension(originalFilename);
        if (!ALLOWED_EXTENSIONS.contains(extension)) {
            throw new InvalidFileException(
                    "Unsupported file extension. Allowed formats: JPG, JPEG, PNG, WEBP."
            );
        }

        String contentType = file.getContentType();
        List<String> allowedContentTypes = appProperties.getUpload().getAllowedContentTypes();
        if (contentType == null || !allowedContentTypes.contains(contentType.toLowerCase(Locale.ROOT))) {
            throw new InvalidFileException(
                    "Unsupported image content type. Allowed types: image/jpeg, image/png, image/webp."
            );
        }

        byte[] bytes;
        try {
            bytes = file.getBytes();
        } catch (IOException ex) {
            throw new InvalidFileException("Failed to read uploaded image bytes.");
        }

        if (bytes.length == 0) {
            throw new InvalidFileException("Uploaded image file contains no data.");
        }

        if (!hasValidImageSignature(bytes)) {
            throw new InvalidFileException("Uploaded file content is not a valid JPEG, PNG, or WebP image.");
        }

        return bytes;
    }

    public String sanitizeFilename(String originalFilename) {
        if (originalFilename == null || originalFilename.isBlank()) {
            return "retina.jpg";
        }
        String baseName = originalFilename.replace("\\", "/");
        int lastSlash = baseName.lastIndexOf('/');
        if (lastSlash >= 0) {
            baseName = baseName.substring(lastSlash + 1);
        }
        return baseName.replaceAll("[^a-zA-Z0-9._-]", "_");
    }

    public String extractExtension(String filename) {
        if (filename == null) {
            return "";
        }
        int dotIndex = filename.lastIndexOf('.');
        if (dotIndex < 0 || dotIndex == filename.length() - 1) {
            return "";
        }
        return filename.substring(dotIndex + 1).toLowerCase(Locale.ROOT);
    }

    private boolean hasValidImageSignature(byte[] bytes) {
        // JPEG: FF D8 FF
        if (bytes.length >= 3
                && (bytes[0] & 0xFF) == 0xFF
                && (bytes[1] & 0xFF) == 0xD8
                && (bytes[2] & 0xFF) == 0xFF) {
            return true;
        }
        // PNG: 89 50 4E 47 0D 0A 1A 0A
        if (bytes.length >= 8
                && (bytes[0] & 0xFF) == 0x89
                && bytes[1] == 'P'
                && bytes[2] == 'N'
                && bytes[3] == 'G') {
            return true;
        }
        // WEBP: RIFF....WEBP
        return bytes.length >= 12
                && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F'
                && bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' && bytes[11] == 'P';
    }
}
