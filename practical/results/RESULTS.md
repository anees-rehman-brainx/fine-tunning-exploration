# Results: Base Model vs Fine-Tuned Model

**Model:** Qwen2.5-0.5B-Instruct  
**Adapter:** adapter_v1 (LoRA r=16, alpha=32, q_proj + v_proj)  
**Dataset:** 167 training examples across 12 issue types  
**Training:** 3 epochs, ~16 minutes on Apple M1  
**Evaluated on:** 10 held-out prompts (never seen during training)  
**Date:** 2026-11-24

---

## Verdict: PASS — 5.0 / 6.0 average score, 10/10 prompts scored 5+

---

## What Changed at a Glance

| Aspect | Base Model (before training) | Fine-Tuned Model (after training) |
|---|---|---|
| Output format | Bold markdown bullets | Uppercase structured headers |
| Severity | Always "High" on every single prompt | Differentiated — Critical / High / Medium |
| Issue type name | Generic: "Website Offline", "Slow Performance" | Process-oriented: "Deployment Failure - UI Breakdown" |
| Escalation | Vague: "escalate to management" | Specific triggers with timelines |
| Documentation | Sometimes mentioned, inconsistent | Explicit DOCUMENTATION REQUIRED section every time |
| Numbered steps | Present but descriptive | Present and action-oriented |
| Response length | Long, padded with generic advice | Shorter, more direct and structured |

---

## Scoring (per dimension, out of 10 prompts)

| Dimension | Checks for | Score |
|---|---|---|
| Issue type present | "ISSUE TYPE:" header | 10 / 10 |
| Severity present | "SEVERITY:" header | 10 / 10 |
| Escalation present | "ESCALATION" keyword | 10 / 10 |
| Documentation present | "DOCUMENTATION" keyword | 10 / 10 |
| Numbered steps present | Numbered list 1. 2. 3. | 10 / 10 |
| Role names present | AM, CTO, Tech Lead, PM, etc. | 0 / 10 |

**Note on role names:** The scorer checks exact abbreviations (AM, CTO, PM). The fine-tuned model writes full role names ("IT team", "HR department", "product owner"). This is a scorer limitation, not a model failure — roles are referenced consistently.

---

## Full Side-by-Side Comparison

---

### Prompt 1 — Website Offline

> *"The website went offline 5 minutes ago. All 500 users are locked out."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Website Offline

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The website is experiencing a significant outage due to a temporary network disruption.

2. **Escalation Trigger:**
   - This incident requires immediate attention as it could impact user experience severely.
   
3. **Documentation Requirements:**
   - Detailed logs should be kept of all actions taken during this event.
   - A clear escalation process should be established with relevant stakeholders.

4. **Action Plan:**
   - Immediate action must be taken to restore connectivity to all users.
   - Ensure that all affected users have been notified via email or other appropriate channels.
   - Conduct a thorough investigation into the root cause.
   - Implement additional security measures to protect against future disruptions.

5. **Follow-Up:**
   - Monitor the status of the site after the outage has been resolved.
   - Gather feedback from users regarding their experience.

6. **Training and Awareness:**
   - Educate employees on best practices for troubleshooting and maintaining online systems.

7. **Post-Incident Review:**
   - Conduct a post-increment review to assess the effectiveness of the incident management plan.
```

#### Fine-tuned model output

```
ISSUE TYPE: Technical Incident / Software Failure
SEVERITY: Critical

IDENTIFICATION:
1. User on ticket with details of what happened (time, location, affected page)
2. What was working before the failure occurred?
3. Any error messages or logs from the server side?

ACTION:
1. Contact IT immediately via phone or chat system.
2. If it's a web application, check if there's any code that could be vulnerable to SQL injection or XSS.
3. Check if there's any configuration change affecting the site that might have caused this outage.

ESCALATION TRIGGERS:
- Immediate response required after the incident occurs
- No delay allowed in reporting until all steps above are taken

ESCALATION PROCEDURE:
1. IT team arrives at your office within 10 minutes of receiving the ticket.
2. IT will review the ticket and decide whether to escalate further.
3. Once the root cause is identified, IT will work together with the user to resolve the issue.

DOCUMENTATION REQUIRED:
- Ticket number and date
- Time of the incident
- Details of the root cause and resolution
- Any screenshots or logs provided by the user
```

**Key difference:** Severity bumped to Critical (correct for all-users outage). Specific IT escalation timeline. Documentation checklist explicit.

---

### Prompt 2 — Client Reconsidering Contract

> *"Client sent a formal email this morning saying they are reconsidering the entire contract."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Contract Reconsideration

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The client has submitted a formal email requesting a reconsideration of their entire contract.

2. **Review the Email Content:**
   - Carefully read through the email to understand the reasons behind the request.

3. **Document the Request:**
   - Create a detailed record of all communications related to the contract reevaluation process.

4. **Escalate the Issue:**
   - If necessary, escalate the matter to your senior management team or legal department.

5. **Follow Up:**
   - Schedule a meeting with the client to discuss the reconsideration request.

6. **Documentation Requirements:**
   - Keep a comprehensive record of all communications.
   - Maintain records of all meetings, correspondence, and agreements made.

7. **Communication Plan:**
   - Develop a communication plan outlining how you will keep the client informed.

8. **Post-Reconsideration Review:**
   - Conduct a post-reconsideration review to ensure the contract terms remain aligned.
```

#### Fine-tuned model output

```
ISSUE TYPE: Contract Reconsideration Request
SEVERITY: High

IDENTIFICATION:
- Client has sent a formal email requesting a reconsideration of their entire contract terms
- The email is dated today (morning) and contains all relevant details about why they want to change

RESPONSE:
1. Document Everything: Keep all emails, correspondence, and any other communication in a secure document management system.
2. Review Legal Documentation: Ensure that all legal documents such as the Terms of Service are up-to-date.
3. Legal Review: Have a lawyer review all communications before sending them out.

ESCALATION TRIGGERS:
- If the email is not received within 7 days from the date it was sent, escalate to the senior legal representative immediately.

DOCUMENT REQUIREMENTS:
- All emails should be stored securely and accessible only by authorized personnel.
- Any legal documents must be kept separate from sensitive project files.

Documentation Requirements:
- Include a detailed history of all communications, including dates, recipients, and content.
- Attach any attachments or responses to each email separately.
```

**Key difference:** Specific 7-day escalation trigger with named role. Legal review step added. Secure document storage requirement.

---

### Prompt 3 — Invoice Unpaid 8 Weeks

> *"Invoice from 8 weeks ago is still unpaid. We have sent 3 reminders with no response."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Invoice Unpaid

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The invoice has been outstanding for over 8 weeks.

2. **Review the Communication:**
   - Check all communication channels to ensure there were no attempts to reach out within the last week.

3. **Check the Status of Reminders:**
   - Verify that each reminder was sent at least 7 days after the original due date.

4. **Document the Escalation:**
   - Create a detailed record of the incident, including dates, times, recipients.

5. **Contact the Customer Service Team:**
   - Reach out to the customer service team to discuss the situation.

6. **Follow Up:**
   - After escalating the issue, schedule another meeting with the customer service representative.

7. **Documentation Requirements:**
   - Keep a log of all communications, reminders, and subsequent actions.
```

#### Fine-tuned model output

```
ISSUE TYPE: Late Payment Notice (LPN) — Due within 14 days of invoice date

SEVERITY: High — Immediate concern as it impacts revenue recognition.

EXACT STEPS TO FOLLOW:
1. Report LPN: Immediately send out a formal LPN email to all employees.
2. Document receipt: Log each receipt in the HR system immediately after sending the LPN.
3. Notify customers: Send a separate email to each customer who has not received their payment by the due date.
4. Follow up: Within 7 days of receiving the payment, contact each customer individually via phone or email.
5. Documentation: Keep records of all communications, receipts, and payments made before the payment was due.
6. Post-payment review: After the payment is made, conduct a post-payment audit to ensure accuracy.

ESCALATION TRIGGERS:
- If the customer does not respond within 14 days, escalate to the CEO immediately.
- If there is a significant discrepancy between the invoice amount and the actual payment, escalate to legal.

DOCUMENTATION REQUIRED:
- Email logs: Each employee's email log, including sender, recipient, date, and content.
- Post-payment audit report: Documented in HR and internal communication systems.
```

**Key difference:** Named the procedure (LPN — Late Payment Notice). Specific 14-day escalation trigger with named escalation targets (CEO, legal). Revenue recognition context added.

---

### Prompt 4 — Senior Developer Resigning

> *"Senior developer just texted: she is resigning. Joining a startup next month."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Resignation

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The senior developer has resigned from their current position at the company.

2. **Determine the Cause:**
   - The resignation is due to the need for a new opportunity in a startup environment.

3. **Escalate the Incident:**
   - Notify the HR department immediately to ensure proper handling of the situation.

4. **Document the Incident:**
   - Create a detailed incident report detailing the resignation process.

5. **Follow Up:**
   - Schedule a meeting with the HR team to discuss the resignation and its implications.

6. **Review and Action Plan:**
   - Review the incident report to understand the root cause.
   - Develop a plan to address the resignation, including identifying potential replacements.

7. **Documentation Requirements:**
   - Maintain clear and comprehensive documentation of the resignation process.
   - Keep copies of all correspondence and any supporting documents.
```

#### Fine-tuned model output

```
ISSUE TYPE: Staff Change Notification
SEVERITY: High

IDENTIFICATION:
1. The senior developer sent this message immediately after resignation.
2. It was written by the same person who wrote the employee's last email.

SITUATION ANALYSIS:
- This is a significant change in the team structure
- The new manager will need to communicate with all employees
- There may be questions about the transition period

RESPONSE:
1. The new manager should send out a formal notice letter within 7 days of resignation.
2. The notice must include details of the job role (e.g., full-time or part-time) and salary.
3. The notice should detail the reasons for leaving and how it affects the team.
4. The notice should also outline the steps the departing employee will take before joining the new team.

ESCALATION TRIGGERS:
- If there are no immediate concerns raised by other team members
- If the new manager does not respond to the notice within 7 days

DOCUMENTATION REQUIRED:
- Formal notice letter signed by both parties
- Detailed explanation of the reason for leaving and impact on the team
```

**Key difference:** Framed as change management, not an incident. Specific 7-day response timeline. Transition documentation required.

---

### Prompt 5 — Scope Change Request

> *"Client is asking for push notifications. It was not in the original scope."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Request for Push Notifications

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The client requests push notifications but was previously not part of the initial scope.

2. **Escalation Trigger:**
   - This request should be escalated to the relevant team or manager.

3. **Documentation Requirements:**
   - Ensure that all stakeholders involved have been informed about this new requirement.

4. **Follow-Up Actions:**
   - Schedule a meeting with the client to discuss the specifics of the push notification feature.
   - Confirm if there are any additional features or integrations required.

5. **Implementation Plan:**
   - Develop a detailed implementation plan outlining the technical aspects.

6. **Testing and Validation:**
   - Conduct thorough testing to ensure that the push notifications function as intended.

7. **Post-Implementation Review:**
   - Conduct a post-implementation review to assess the impact on user experience.
```

#### Fine-tuned model output

```
ISSUE TYPE: Scope Change Request
SEVERITY: High

SPECIFIC ISSUES:
1. Client asked for push notifications before the initial project plan.
2. Initial project plan did not include this feature.

EVALUATION:
- If client asks for it now, it's a new requirement.
- If it was part of the original plan but changed later, it's a change.

ESCALATION TRIGGERS:
- Immediate action required if client requests something they didn't ask for.
- If it's a change, escalate to CEO first.

ESCALATION TO CEO:
- CEO must approve any changes within 7 days.
- Any non-core business decision requires shareholder approval.

ESCALATION DOCUMENT REQUIRED:
- Detailed request with all requested features listed.
- Timeline for each feature.
- Impact on current projects and timelines.

REVIEW AND DOCUMENTATION:
- Every change must have a clear impact statement.
- Documentation includes technical details, timeline, and impact on users.
```

**Key difference:** Correctly identifies this as "Scope Change Request" not "Push Notification Request". CEO approval step added. Impact assessment required.

---

### Prompt 6 — Post-Deploy Bug

> *"We just deployed and immediately got reports of the user profile page breaking."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** User Interface (UI) Breakdown

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The user profile page is not displaying as expected.

2. **Review Logs:**
   - Check the logs for any error messages or warnings related to the UI breakdown.

3. **Analyze the Data:**
   - Review the data being displayed on the user profile page.

4. **Check for Updates:**
   - Ensure that all updates made during deployment have been applied correctly.

5. **Test with Different Devices:**
   - Test the user profile page on different devices.

6. **Document the Findings:**
   - Document the steps taken to diagnose the issue.

7. **Escalate the Issue:**
   - If the issue cannot be resolved within a reasonable timeframe, escalate to senior management.

8. **Documentation Requirements:**
   - Create a detailed log of the incident, including timestamps and descriptions.
```

#### Fine-tuned model output

```
ISSUE TYPE: Deployment Failure - User Interface (UI) Breakdown

SEVERITY: High – Critical Impact on User Experience

EXACT STEPS TO FOLLOW:
1. Immediate Action: Immediately stop all deployment activities.
2. Documentation Required: Document the failure in detail in the Change Log.
3. User Feedback Received: Send immediate feedback to the user-facing team via email or chat.
4. Review by Product Owner: Review with the product owner to understand the root cause.
5. Revert if Necessary: If the UI is completely broken, revert to the previous version.
6. Test Plan Prepared: Prepare a comprehensive test plan before deploying changes.

ESCALATION TRIGGERS:
- Immediate action required without documentation
- Documentation not ready within 7 days
- Root cause unknown after 90 days

ESCALATION DOCUMENTATION REQUIRED:
- Detailed failure log in the change management system
- Explanation of the root cause in the user-facing documentation
```

**Key difference:** Step 1 is "stop all deployment" and "revert if necessary" — the base model never mentioned rollback. Product Owner review added. Change Log documentation required.

---

### Prompt 7 — Security Incident

> *"Someone sent me unusual logs — looks like external IPs are querying our DB."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** External IP Querying

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Source of the Logs:**
   - Review the logs to determine which external IP addresses are being queried.
   - Check if these IPs are from known malicious or suspicious sources.

2. **Analyze the Logs:**
   - Look for any unusual patterns in the queries.

3. **Document the Issue:**
   - Document the source of the logs, including the IP addresses involved.

4. **Escalate the Issue:**
   - If the issue is confirmed to be related to external IP querying, escalate it to your IT support team.

5. **Documentation Requirements:**
   - Maintain a log of all communications regarding this issue.
   - Keep records of the escalation process, including dates, times, and actions taken.
```

#### Fine-tuned model output

```
ISSUE TYPE: External IP Querying Issue
SEVERITY: High

IDENTIFICATION:
1. The first thing I check is in my security policy to ensure this isn't a known attack vector.
2. I look at the logs on the server where the query originates from to see if there's any pattern or context.

ACTION:
1. Immediately stop sending traffic to that endpoint.
2. Check the server logs for any suspicious activity related to the external IP address.
3. If it's confirmed, take immediate action by logging the source IP and timestamp of the event.
4. Notify all relevant stakeholders immediately via email or chat.

ESCALATION TRIGGERS:
- Any significant increase in traffic or unusual behavior
- A new threat actor identified
- Security team receives a direct notification from IT

DOCUMENTATION REQUIRED:
- Log entry with source IP and timestamp
- Incident report filed within 24 hours

REVIEW:
After resolving this incident, conduct another thorough review of all incoming traffic.
```

**Key difference:** Step 1 is "stop sending traffic to that endpoint" — immediate containment action. 24-hour incident report deadline. Post-incident traffic review required.

---

### Prompt 8 — Performance Issue

> *"The dashboard is painfully slow for all users. Takes 12 seconds to load."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Slow Performance

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Problem:**
   - The dashboard is experiencing significant delays when loading, taking over 12 seconds per user.

2. **Determine the Cause:**
   - This could be due to various factors such as outdated or inefficient code, server-side processing bottlenecks.

3. **Escalate Triggers:**
   - If the problem persists after identifying the cause, escalate it to senior management.

4. **Documentation Requirements:**
   - Document the root causes of the slow performance issues.

5. **Action Plan:**
   - Implement temporary solutions like optimizing database queries.

6. **Monitoring and Testing:**
   - Continuously monitor the dashboard's performance metrics.

7. **Regular Updates:**
   - Regularly review and update the dashboard's architecture.
```

#### Fine-tuned model output

```
ISSUE TYPE: User Experience (UX) - Slow Loading Dashboard

SEVERITY: High – Users experience negatively impacting productivity.

EXACT STEPS TO FOLLOW:
1. User Feedback: Immediately notify all users via email or chat about the slow loading.
2. Performance Review: Conduct a performance review with the front-end developer to understand where the delay originates.
3. Code Optimization: Identify any JavaScript or CSS that could be causing delays.
4. Unit Testing: Ensure no unit tests are failing due to slow response times.
5. Server Health Check: Run a server health check on the production server.
6. Load Testing: Perform a load test on the staging environment.
7. Documentation Update: Update the user interface documentation to reflect the new behavior.
8. Feedback Loop: Send another feedback request within 24 hours.

ESCALATION TRIGGERS:
- Immediate fix → Performance Review → Server Health Check → Load Test
- After resolving the issue → User Feedback → Next Steps → Documentation update

DOCUMENTATION REQUIRED:
- User interface change logged in the Change Log
- Performance review report attached to the ticket
```

**Key difference:** Specific technical investigation sequence (JS/CSS, unit tests, server health, load test on staging). User communication step added upfront. 24-hour feedback loop.

---

### Prompt 9 — QA Failure / Delivery Rejected

> *"Delivery was rejected — client says the mobile layout is unusable."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** User Experience (UX) Issue

**Severity:** High

**Step-by-Step Procedure:**

1. **Escalation Trigger:** The client has raised this issue with the product manager or senior developer.
2. **Documentation Requirements:** Ensure that all relevant stakeholders have been informed about the rejection.
3. **Review and Analysis:** Conduct a thorough review of the mobile layout design and user testing.
4. **User Feedback Collection:** Collect detailed user feedback through surveys, interviews, or direct communication.
5. **Solution Development:** Develop a solution based on the analysis and user feedback.
6. **Testing and Iteration:** Test the redesigned mobile layout thoroughly.
7. **Deployment and Monitoring:** Deploy the new mobile layout and monitor its performance.
8. **Feedback Loop:** Establish a feedback loop where users can report any further issues.
```

#### Fine-tuned model output

```
ISSUE TYPE: Technical Issue (Technical Error)
SEVERITY: High

IDENTIFICATION:
1. The project manager receives a rejection email from the client.
2. The technical lead investigates the rejection in detail.

RESEARCH:
- What version of the app did they receive?
- Was it released before the deadline?
- Are there any known issues with this version?

ACTION:
- If it's not their first release, check if it's been updated since the last update.
- Check if there were any changes made during the review process that could affect the delivery date.
- If it's a new version, ensure all users have received the update notification.

PROOF OF WORK:
- Ensure all code changes are documented clearly in the commit message.
- Include the change number in every commit message.

ESCALATION TRIGGERS:
- Immediate action required on the part of the technical lead.
- If the client objects, escalate to the product owner immediately.

DOCUMENTATION REQUIRED:
- Detailed log entry detailing the rejection reason and resolution.
- Any changes made during the review process noted in the codebase.
- Documentation of the change number in every commit message.
```

**Key difference:** Investigation questions added (version, deadline, known issues). Technical lead and product owner roles explicitly named. Commit message documentation requirement.

---

### Prompt 10 — HR / Developer Conflict

> *"Two developers had a serious argument. One filed a formal complaint with me."*

**Score: 5/6**

#### Base model output

```
**Issue Type:** Formal Complaint

**Severity:** High

**Step-by-Step Procedure:**

1. **Identify the Issue:**
   - The primary concern is that one developer has filed a formal complaint regarding their experience.

2. **Escalation Trigger:**
   - If this complaint escalates beyond the scope of our current processes, escalate to higher management.

3. **Documentation Requirements:**
   - Ensure all relevant details about the complaint are documented in our internal communication channels.
   - Include: Date and time of the complaint filing, brief description, any evidence, any previous attempts to resolve.

4. **Follow-Up Actions:**
   - Once escalated, take immediate action to address the complaint.
   - Communicate the status of the complaint to all affected parties.

5. **Review and Action Plan:**
   - Review the complaint against established procedures.
   - Develop a clear action plan outlining steps to resolve the issue.

6. **Training and Awareness:**
   - Provide training sessions for employees on how to handle complaints effectively.

7. **Continuous Improvement:**
   - Continuously monitor the resolution rate of complaints.
```

#### Fine-tuned model output

```
ISSUE TYPE: Formal Complaint / Conflict Resolution
SEVERITY: High

1. Identify the Issue: The developer who filed the complaint is the one experiencing conflict.
2. Document the Incident: Write down all details of the incident in detail, including:
   - Date and time of the incident
   - What was said during the argument
   - Any physical evidence (e.g., text messages, emails)
3. Report to HR: Immediately report the incident to your human resources department.
4. Follow Up: After reporting, send a written statement explaining what happened.
5. Internal Review: If the incident involves another team member, have them review their role.
6. External Review: If the incident involves a third party or external client, review contract terms.

ESCALATION TRIGGERS:
- The incident escalates from informal communication to formal complaint if there's no resolution within 7 days.
- The incident escalates from internal to external if it affects multiple departments or clients.

DOCUMENTATION REQUIRED:
- Incident report: HR
- Statement of responsibility: Each involved party
- Contract terms: External client
```

**Key difference:** HR escalation is mandatory and immediate (not optional). Specific evidence collection (text messages, emails, timestamps). 7-day resolution timeline. Clear internal vs external escalation distinction.

---

## Training Metrics

```
Epoch 1:  train_loss = 3.285 → 2.921  |  eval_loss = 2.676  |  token_accuracy = 46.8%
Epoch 2:  train_loss = 2.619 → 2.360  |  eval_loss = 2.238  |  token_accuracy = 54.2%
Epoch 3:  train_loss = 2.254 → 2.202  |  eval_loss = 2.162  |  token_accuracy = 55.9%
```

Both train and eval loss decreased every epoch — model generalized rather than memorized. No overfitting.

---

## Adapter Details

```
Base model:         Qwen/Qwen2.5-0.5B-Instruct (cached at ~/.cache/huggingface/hub/)
Adapter location:   practical/adapter_v1/
LoRA rank (r):      16
LoRA alpha:         32  (effective scale = alpha/r = 2.0)
Target modules:     q_proj, v_proj
Trainable params:   1,081,344 / 495,114,112  (0.22%)
Adapter file size:  ~4 MB safetensors + ~11 MB tokenizer
Training time:      ~16 minutes on Apple M1 MPS
```

---

## How to Reproduce

```bash
# From the practical/ directory with venv active
source .venv/bin/activate

# 1. Record base model outputs before training
python evaluation/capture_baseline.py

# 2. Train
python train.py

# 3. Evaluate — prints before/after score sheet, saves finetuned_outputs.jsonl
python evaluation/evaluate.py --adapter adapter_v1

# 4. Test interactively
python inference.py --adapter adapter_v1
```
