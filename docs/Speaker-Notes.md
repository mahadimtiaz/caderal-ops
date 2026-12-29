# Speaker notes

For `Cadral-Presentation-Slides.pdf`.

## 1. An AI team that runs customer service

Hello everyone. This project is an AI system that does customer service for an online shop. The shop is called Thistle and Pine. It is not a real shop. All the customers and orders are made up, so no real person’s data is used.

## 2. Online shops get the same messages all day

A shop gets many messages. Most are simple. Some are about money. A few are serious. The goal is to let the AI do the simple work and pass serious cases to a person.

## 3. Every message follows the same path

Follow the arrows from left to right. First we save the message. Then the router decides who should handle it. There are three helpers. At the end, the customer gets a reply, and we keep a record of what the AI did and why.

## 4. Answers come from the shop’s own documents

The AI does not answer from memory. It searches the shop documents. It starts with 237 pieces, keeps 20, then keeps the best 5. This method is called RAG, which means retrieval augmented generation. In our test it got 40 out of 40.

## 5. The AI never decides about money

This is the most important idea in the project. AI can be tricked by clever messages. So we do not let the AI decide about money. Normal code makes that decision. All five security tests passed.

## 6. The refund rules in action

These are four demo customers. Emma gets her refund straight away. Daniel’s order costs too much, so a person must check it. Olivia’s order is cheap, but she has had three refunds recently. Mohammed is too late.

## 7. Training made the router twice as accurate

The router uses a small AI model. Before training it was right less than half the time. After three minutes of training it was right 95 percent of the time. We tested it on 120 new messages that it had not seen.

## 8. Policy questions are still the hardest type

This table shows each type of message. Most types are now perfect or nearly perfect. Policy questions are the weak point, with 15 out of 20. They often sound like product or order questions. More training examples of this type would help.

## 9. The full system passed 57 of 62 tests

We tested the whole system with 62 realistic cases. It passed 57, which is 91.9 percent. Every escalation and security test passed. The five failures were fixed and checked one by one, but there is no record of a second full run, so 57 out of 62 is the official score.

## 10. It is cheap to run, but not instant

The cost is very low, about 29 cents for a thousand cases. Speed is a weaker point. A normal reply takes about 7 seconds. The free plan also limits us to about 121 cases a day.

## 11. People stay in control

The AI does not work alone. Staff can see every conversation and fix replies. When they fix a support reply, the AI learns from it. Managers get a report every day.

## 12. The main system was built in stages

The plan had five days. These are the stage names from the plan, with the real times the work was saved to GitHub. Day 5, the final write-up and video, is not marked as finished in the project files.

## 13. What would need to change for a real shop

This is a demo, so it has limits. The biggest are the free AI plan and running on one computer. The first thing I would do next is run the full test again.

## 14. Let AI do the simple work. Let code guard the money. Let people handle the serious cases.

These are the three main ideas. Thank you for listening. I am happy to answer questions.
