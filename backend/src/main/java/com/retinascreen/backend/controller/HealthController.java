package com.retinascreen.backend.controller;

import com.retinascreen.backend.client.FastApiClient;
import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.dto.ApiResponse;
import com.retinascreen.backend.dto.HealthResponse;
import lombok.extern.slf4j.Slf4j;
import org.bson.Document;
import org.springframework.data.mongodb.core.MongoTemplate;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.time.LocalDateTime;

@Slf4j
@RestController
@RequestMapping("/api/health")
public class HealthController {

    private final MongoTemplate mongoTemplate;
    private final FastApiClient fastApiClient;
    private final AppProperties appProperties;

    public HealthController(
            MongoTemplate mongoTemplate,
            FastApiClient fastApiClient,
            AppProperties appProperties
    ) {
        this.mongoTemplate = mongoTemplate;
        this.fastApiClient = fastApiClient;
        this.appProperties = appProperties;
    }

    @GetMapping
    public ResponseEntity<ApiResponse<HealthResponse>> checkHealth() {
        String dbStatus = checkMongoStatus();
        String mlStatus = fastApiClient.isHealthy() ? "UP" : "DOWN";
        String overallStatus = ("UP".equals(dbStatus) && "UP".equals(mlStatus)) ? "UP" : "DEGRADED";

        HealthResponse health = HealthResponse.builder()
                .status(overallStatus)
                .database(dbStatus)
                .mlService(mlStatus)
                .fastApiBaseUrl(appProperties.getFastApi().getBaseUrl())
                .timestamp(LocalDateTime.now())
                .build();

        return ResponseEntity.ok(ApiResponse.ok("Backend health status retrieved", health));
    }

    private String checkMongoStatus() {
        try {
            Document result = mongoTemplate.executeCommand(new Document("ping", 1));
            Object ok = result.get("ok");
            return ok != null && Double.parseDouble(ok.toString()) == 1.0 ? "UP" : "DOWN";
        } catch (Exception ex) {
            log.warn("MongoDB health ping failed: {}", ex.getMessage());
            return "DOWN";
        }
    }
}
