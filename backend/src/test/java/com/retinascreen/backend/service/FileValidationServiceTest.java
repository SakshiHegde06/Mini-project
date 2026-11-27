package com.retinascreen.backend.service;

import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.exception.InvalidFileException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockMultipartFile;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class FileValidationServiceTest {

    private FileValidationService fileValidationService;

    @BeforeEach
    void setUp() {
        AppProperties properties = new AppProperties();
        properties.getUpload().setMaxFileSizeBytes(1024 * 1024);
        fileValidationService = new FileValidationService(properties);
    }

    @Test
    void acceptsValidPngBytes() {
        byte[] pngHeader = new byte[]{(byte) 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2};
        MockMultipartFile file = new MockMultipartFile(
                "image",
                "fundus.png",
                "image/png",
                pngHeader
        );

        byte[] result = fileValidationService.validateAndReadBytes(file);
        assertThat(result).isEqualTo(pngHeader);
    }

    @Test
    void acceptsValidJpegBytes() {
        byte[] jpegHeader = new byte[]{(byte) 0xFF, (byte) 0xD8, (byte) 0xFF, (byte) 0xE0, 0, 16};
        MockMultipartFile file = new MockMultipartFile(
                "image",
                "retina.jpg",
                "image/jpeg",
                jpegHeader
        );

        byte[] result = fileValidationService.validateAndReadBytes(file);
        assertThat(result).isEqualTo(jpegHeader);
    }

    @Test
    void rejectsEmptyFile() {
        MockMultipartFile file = new MockMultipartFile(
                "image",
                "retina.jpg",
                "image/jpeg",
                new byte[0]
        );

        assertThatThrownBy(() -> fileValidationService.validateAndReadBytes(file))
                .isInstanceOf(InvalidFileException.class)
                .hasMessageContaining("must not be empty");
    }

    @Test
    void rejectsUnsupportedExtension() {
        MockMultipartFile file = new MockMultipartFile(
                "image",
                "notes.txt",
                "text/plain",
                "hello".getBytes()
        );

        assertThatThrownBy(() -> fileValidationService.validateAndReadBytes(file))
                .isInstanceOf(InvalidFileException.class)
                .hasMessageContaining("Unsupported file extension");
    }

    @Test
    void rejectsSpoofedImageContent() {
        MockMultipartFile file = new MockMultipartFile(
                "image",
                "fake.png",
                "image/png",
                "NOT_A_REAL_PNG".getBytes()
        );

        assertThatThrownBy(() -> fileValidationService.validateAndReadBytes(file))
                .isInstanceOf(InvalidFileException.class)
                .hasMessageContaining("not a valid JPEG, PNG, or WebP image");
    }
}
