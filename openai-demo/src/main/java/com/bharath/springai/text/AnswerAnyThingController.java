package com.bharath.springai.text;

import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import com.bharath.springai.services.OpenAiService;

@Controller
public class AnswerAnyThingController {

	@Autowired
    private OpenAiService service;

    @GetMapping("/showAskAnything")
    public String showAskAnything() {
         return "askAnything";
    }

    @PostMapping("/askAnything")
    public String askAnything(@RequestParam("question") String question, Model model) {
        try {
            ChatResponse response = service.generateAnswer(question);
            System.out.println(response);
            model.addAttribute("question", question);
            model.addAttribute("answer", response.getResult().getOutput().getText());
        } catch (Exception e) {
            if (e.getMessage() != null && e.getMessage().contains("You exceeded your current quota")) {
                model.addAttribute("question", question);
                model.addAttribute("answer", "Error: You exceeded your current quota, please check your plan and billing details.");
            } else {
                // For other exceptions
                model.addAttribute("question", question);
                model.addAttribute("answer", "An unexpected error occurred: " + e.getMessage());
            }
        }
        return "askAnything";
    }
}