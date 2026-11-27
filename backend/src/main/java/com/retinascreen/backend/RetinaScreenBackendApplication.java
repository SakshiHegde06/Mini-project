package com.retinascreen.backend;

import com.retinascreen.backend.config.AppProperties;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

@SpringBootApplication
@EnableConfigurationProperties(AppProperties.class)
public class RetinaScreenBackendApplication {

    public static void main(String[] args) {
        SpringApplication.run(RetinaScreenBackendApplication.class, args);
    }
}
