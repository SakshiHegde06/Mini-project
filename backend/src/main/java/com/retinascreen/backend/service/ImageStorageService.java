package com.retinascreen.backend.service;

import com.retinascreen.backend.config.AppProperties;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.UUID;

@Slf4j
@Service
public class ImageStorageService {

    private final AppProperties appProperties;
    private final FileValidationService fileValidationService;

    public ImageStorageService(AppProperties appProperties, FileValidationService fileValidationService) {
        this.appProperties = appProperties;
        this.fileValidationService = fileValidationService;
    }

    /**
     * Persists uploaded image bytes to local disk when configured, returning the stored path
     * or null if disk persistence is disabled.
     */
    public String storeIfEnabled(byte[] imageBytes, String originalFilename) {
        if (!appProperties.getUpload().isSaveToDisk()) {
            return null;
        }

        String extension = fileValidationService.extractExtension(originalFilename);
        String storedFileName = UUID.randomUUID() + (extension.isEmpty() ? "" : "." + extension);

        Path uploadRoot = Paths.get(appProperties.getUpload().getDir()).toAbsolutePath().normalize();
        Path targetPath = uploadRoot.resolve(storedFileName).normalize();
        if (!targetPath.startsWith(uploadRoot)) {
            throw new IllegalStateException("Resolved storage path escapes upload directory.");
        }

        try {
            Files.createDirectories(uploadRoot);
            Files.write(targetPath, imageBytes);
            return Paths.get(appProperties.getUpload().getDir(), storedFileName)
                    .toString()
                    .replace("\\", "/");
        } catch (IOException ex) {
            // Do not fail screening if optional local disk caching encounters an IO error
            log.warn("Could not store uploaded image to disk at {}: {}", targetPath, ex.getMessage());
            return null;
        }
    }
}
