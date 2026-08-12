"""Generate the labeled sample email dataset (Section XII).

Writes ``data/sample_emails.json`` (source of truth) and
``data/sample_emails.csv`` (spreadsheet-friendly export).

Dataset contents (50 messages) mirror the paper's target user — students and
early-career professionals — and span faculty communication, internship and
placement correspondence, peer scheduling, administrative circulars, plus
edge cases (very short messages, ambiguous follow-ups) and two near-duplicate
pairs for the Duplicate Handling Rate metric.

Run:
    python scripts/build_dataset.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# category, requires_reply, urgency_high
# requires_reply: yes for request/follow-up/meeting families, no for
# informational / low-priority (per Algorithm 1's reply gate).

DATASET = [
    # ------------------------------------------------------------------ #
    # URGENT REQUESTS (8)                                                #
    # ------------------------------------------------------------------ #
    {
        "id": "em001", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "REVISED DRAFT - SUBMIT TODAY",
        "body": (
            "Dear Student,\n\nPlease submit the revised draft of your project report "
            "before 5 pm today. The department needs it for review tomorrow morning. "
            "Any late submission will not be accepted.\n\nRegards,\nProf. Meera Krishnan"
        ),
        "expected_deadlines": ["today"],
        "expected_entities": ["Prof. Meera Krishnan"],
        "duplicate_group": "",
        "reference_reply": "Dear Prof. Meera, I will submit the revised draft before 5 pm today.",
        "note": "Deadline today + penalty -> urgent.",
    },
    {
        "id": "em002", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Assessment link - complete ASAP",
        "body": (
            "Hi,\n\nThe placement cell has opened the TCS aptitude assessment for today. "
            "The link expires at noon. Please complete it as soon as possible and do not "
            "share the link.\n\nPlacement Cell"
        ),
        "expected_deadlines": ["noon", "today"],
        "expected_entities": ["TCS", "Placement Cell"],
        "duplicate_group": "",
        "reference_reply": "Hi, thank you. I will complete the assessment before noon today.",
        "note": "Same-day expiry + ASAP -> urgent.",
    },
    {
        "id": "em003", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Urgent: build error on main branch",
        "body": (
            "Hi,\n\nThe build is failing on main and it blocks the demo tomorrow. "
            "Can you look at the error log I attached and fix it tonight? This is urgent.\n\nThanks,\nArjun"
        ),
        "expected_deadlines": ["tonight", "tomorrow"],
        "expected_entities": ["Arjun"],
        "duplicate_group": "",
        "reference_reply": "Hi Arjun, I will look at the build error tonight and push a fix.",
        "note": "Blocking + 'tonight' -> urgent.",
    },
    {
        "id": "em004", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Registration deadline tomorrow",
        "body": (
            "Dear Student,\n\nThis is a reminder that the NSS camp registration form closes "
            "tomorrow at 9 am. If you have not registered, please do so immediately, or your "
            "seat will be released to the waitlist.\n\nAdministrative Office"
        ),
        "expected_deadlines": ["tomorrow"],
        "expected_entities": ["NSS", "Administrative Office"],
        "duplicate_group": "",
        "reference_reply": "Dear Office, I will complete the registration form before tomorrow 9 am.",
        "note": "Short deadline + waitlist penalty.",
    },
    {
        "id": "em005", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Interview confirmation needed by EOD",
        "body": (
            "Hello,\n\nWe would like to confirm your interview slot for the backend developer "
            "position. Please confirm by end of day today, otherwise the slot will be reassigned.\n\nBest,\nHR - TechNova"
        ),
        "expected_deadlines": ["end of day", "today"],
        "expected_entities": ["TechNova", "HR"],
        "duplicate_group": "",
        "reference_reply": "Hello, I confirm my interview slot. Thank you for the opportunity.",
        "note": "EOD confirmation + slot reassignment.",
    },
    {
        "id": "em006", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Corrections on lab report",
        "body": (
            "Student,\n\nThere are formatting errors in the lab report you submitted. Please "
            "correct and resubmit before end of day, or your grade entry will be delayed.\n\nLab Coordinator"
        ),
        "expected_deadlines": ["end of day"],
        "expected_entities": ["Lab Coordinator"],
        "duplicate_group": "",
        "reference_reply": "Sir, I will correct the report and resubmit it today.",
        "note": "Same-day correction required.",
    },
    {
        "id": "em007", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "MOU signing - no later than Friday",
        "body": (
            "Hi,\n\nThe MOU with the university must be signed no later than Friday. Our legal "
            "team is waiting on your countersignature. Please prioritise this.\n\nThanks,\nPriya (Partnerships)"
        ),
        "expected_deadlines": ["Friday"],
        "expected_entities": ["Priya"],
        "duplicate_group": "",
        "reference_reply": "Hi Priya, I will get the MOU countersigned by Friday.",
        "note": "Hard deadline + legal dependency.",
    },
    {
        "id": "em008", "category": "urgent_request", "requires_reply": "yes", "urgency_high": 1,
        "subject": "Emergency contact form - ASAP",
        "body": (
            "Dear Student,\n\nDue to the safety audit tomorrow, all students must fill the "
            "emergency contact form immediately. It takes 2 minutes. Submit before the end of the day.\n\nDean's Office"
        ),
        "expected_deadlines": ["end of the day"],
        "expected_entities": ["Dean's Office"],
        "duplicate_group": "",
        "reference_reply": "Dear Dean's Office, I will fill the emergency contact form today.",
        "note": "ASAP + same-day deadline.",
    },
    # ------------------------------------------------------------------ #
    # ACTION REQUESTS (non-urgent) (8)                                    #
    # ------------------------------------------------------------------ #
    {
        "id": "em009", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Report",
        "body": (
            "Hi,\n\nCould you please share the weekly progress report when you get a chance? "
            "No rush, it is just for the project folder.\n\nThanks,\nRavi"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Ravi"],
        "duplicate_group": "",
        "reference_reply": "Hi Ravi, sure, I will share the report soon.",
        "note": "Request, explicitly no rush.",
    },
    {
        "id": "em010", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Feedback on survey paper",
        "body": (
            "Dear Student,\n\nCould you review the attached survey paper and give me your "
            "feedback notes by next week? Take your time.\n\nProf. Anand"
        ),
        "expected_deadlines": ["next week"],
        "expected_entities": ["Prof. Anand"],
        "duplicate_group": "",
        "reference_reply": "Dear Prof. Anand, I will review the paper and send feedback next week.",
        "note": "Request with a loose deadline.",
    },
    {
        "id": "em011", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Resume upload",
        "body": (
            "Hello,\n\nKindly upload your updated resume to the placement portal when you "
            "have a moment. It is needed for the recruiter profiles.\n\nPlacement Office"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Placement Office"],
        "duplicate_group": "",
        "reference_reply": "Hello, I will upload my resume to the portal soon.",
        "note": "Polite non-urgent request.",
    },
    {
        "id": "em012", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Volunteer form",
        "body": (
            "Hey,\n\nIf you are interested, please fill the volunteer form for the cultural "
            "fest. No deadline, just whenever you can.\n\nShreya"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Shreya"],
        "duplicate_group": "",
        "reference_reply": "Hey Shreya, I will fill the volunteer form.",
        "note": "Optional request.",
    },
    {
        "id": "em013", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Attendance list",
        "body": (
            "Student,\n\nCould you provide the attendance list for last Friday's lab? I need "
            "it to update the register.\n\nLab Assistant"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Lab Assistant"],
        "duplicate_group": "",
        "reference_reply": "Sure, I will send the attendance list.",
        "note": "Simple data request.",
    },
    {
        "id": "em014", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Class notes",
        "body": (
            "Hi,\n\nCan you send me the notes from Monday's DS class? I missed the session. "
            "Whenever you get free.\n\nThanks,\nKaran"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Karan", "DS"],
        "duplicate_group": "",
        "reference_reply": "Hi Karan, I will send you the notes.",
        "note": "Peer request, informal.",
    },
    {
        "id": "em015", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Project topic confirmation",
        "body": (
            "Dear Student,\n\nPlease confirm your final project topic via the form linked "
            "below by end of this month. No action needed if already done.\n\nCourse Coordinator"
        ),
        "expected_deadlines": ["end of this month"],
        "expected_entities": ["Course Coordinator"],
        "duplicate_group": "",
        "reference_reply": "Dear Coordinator, I will confirm my project topic on the form.",
        "note": "Distant deadline, low urgency.",
    },
    {
        "id": "em016", "category": "action_request", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Library book",
        "body": (
            "Hi,\n\nCould you return the library book you borrowed and renew it if you still "
            "need it? Thanks.\n\nLibrarian"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Librarian"],
        "duplicate_group": "",
        "reference_reply": "Hi, I will return the book to the library.",
        "note": "Small request.",
    },
    # ------------------------------------------------------------------ #
    # MEETING COORDINATION (8)                                            #
    # ------------------------------------------------------------------ #
    {
        "id": "em017", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Reschedule project meeting",
        "body": (
            "Hi,\n\nCan we reschedule our project meeting to Thursday afternoon? I have a "
            "class at 2 PM on Wednesday, so Wednesday no longer works.\n\nThanks,\nNikhil"
        ),
        "expected_deadlines": ["Thursday", "Wednesday"],
        "expected_entities": ["Nikhil"],
        "duplicate_group": "dup_meeting",
        "reference_reply": "Hi Nikhil, Thursday afternoon works for me. Let me know the time.",
        "note": "Scheduling change.",
    },
    {
        "id": "em018", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Discussion slot this week",
        "body": (
            "Dear Student,\n\nI would like to discuss your internship progress. Please "
            "schedule a 20-minute slot with me this week.\n\nProf. Lakshmi"
        ),
        "expected_deadlines": ["this week"],
        "expected_entities": ["Prof. Lakshmi"],
        "duplicate_group": "",
        "reference_reply": "Dear Prof. Lakshmi, I will schedule a slot this week.",
        "note": "Meeting request with loose window.",
    },
    {
        "id": "em019", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Sprint sync",
        "body": (
            "Team,\n\nLet us fix a time for the sprint sync this week. Share two slots that "
            "work for you and I will pick one.\n\nScrum Master"
        ),
        "expected_deadlines": ["this week"],
        "expected_entities": ["Scrum Master"],
        "duplicate_group": "",
        "reference_reply": "Hi, Tuesday 11 AM and Thursday 4 PM work for me.",
        "note": "Collaborative scheduling.",
    },
    {
        "id": "em020", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Interview slot selection",
        "body": (
            "Hello,\n\nPlease pick a convenient interview slot from the scheduling link. "
            "Slots are available Monday to Friday next week.\n\nRecruiter - DataWorks"
        ),
        "expected_deadlines": ["next week"],
        "expected_entities": ["DataWorks", "Recruiter"],
        "duplicate_group": "",
        "reference_reply": "Hello, I have picked a slot on the scheduling link.",
        "note": "Meeting/event via link.",
    },
    {
        "id": "em021", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Meeting tomorrow",
        "body": (
            "Hi,\n\nAre you available for a short meeting tomorrow at 2 PM to go over the "
            "demo? Let me know.\n\nRohan"
        ),
        "expected_deadlines": ["tomorrow"],
        "expected_entities": ["Rohan"],
        "duplicate_group": "",
        "reference_reply": "Hi Rohan, yes, 2 PM tomorrow works.",
        "note": "Direct availability question.",
    },
    {
        "id": "em022", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Group study venue",
        "body": (
            "Hey,\n\nWhere should we study for the DBMS quiz? Confirm the library room or "
            "somewhere else.\n\nAnanya"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Ananya", "DBMS"],
        "duplicate_group": "",
        "reference_reply": "Hey Ananya, the library room works for me.",
        "note": "Casual coordination.",
    },
    {
        "id": "em023", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Thesis progress call",
        "body": (
            "Dear Student,\n\nPlease book a call with me to discuss your thesis progress "
            "before the midterm review.\n\nGuide - Dr. Rao"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Dr. Rao"],
        "duplicate_group": "",
        "reference_reply": "Dear Dr. Rao, I will book a call before the review.",
        "note": "Meeting request.",
    },
    {
        "id": "em024", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Club orientation RSVP",
        "body": (
            "Hi,\n\nThe coding club orientation is on Saturday. RSVP with your preferred "
            "time slot so we can plan the batches.\n\nClub Secretary"
        ),
        "expected_deadlines": ["Saturday"],
        "expected_entities": ["Club Secretary"],
        "duplicate_group": "",
        "reference_reply": "Hi, I will RSVP with my preferred slot.",
        "note": "Event + time preference.",
    },
    # ------------------------------------------------------------------ #
    # FOLLOW-UPS (6)                                                      #
    # ------------------------------------------------------------------ #
    {
        "id": "em025", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Re: Project outline",
        "body": (
            "Hi,\n\nFollowing up on the project outline I requested last week. Any update "
            "on when you can send it?\n\nProf. Meera"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Prof. Meera"],
        "duplicate_group": "",
        "reference_reply": "Dear Prof. Meera, I will send the outline shortly.",
        "note": "Chasing a previous request.",
    },
    {
        "id": "em026", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Internship letter status",
        "body": (
            "Hi,\n\nJust checking in on the internship offer letter status. Any update from "
            "the company?\n\nMentor"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Mentor"],
        "duplicate_group": "",
        "reference_reply": "Hi, I will check with the company and update you.",
        "note": "Status check.",
    },
    {
        "id": "em027", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Group assignment",
        "body": (
            "Hey,\n\nChecking in on the group assignment. Have you started your part? Any "
            "update?\n\nDivya"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Divya"],
        "duplicate_group": "",
        "reference_reply": "Hey Divya, yes, I have started my part.",
        "note": "Peer check-in.",
    },
    {
        "id": "em028", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Pending documents",
        "body": (
            "Dear Student,\n\nReminder: a few documents are still pending in your profile. "
            "Please submit them at the earliest.\n\nPlacement Cell"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Placement Cell"],
        "duplicate_group": "",
        "reference_reply": "Dear Placement Cell, I will submit the pending documents.",
        "note": "Reminder / follow-up.",
    },
    {
        "id": "em029", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Re: Interview availability",
        "body": (
            "Hello,\n\nFollowing up on your interview availability for the final round. "
            "Haven't heard back yet.\n\nHR - CodeCraft"
        ),
        "expected_deadlines": [],
        "expected_entities": ["CodeCraft", "HR"],
        "duplicate_group": "",
        "reference_reply": "Hello, apologies for the delay, I am available for the final round.",
        "note": "Chasing availability.",
    },
    {
        "id": "em030", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "ID card collection",
        "body": (
            "Hi,\n\nAny update on the ID card collection schedule? I haven't received a "
            "notification yet.\n\nSameer"
        ),
        "expected_deadlines": [],
        "expected_entities": ["Sameer"],
        "duplicate_group": "",
        "reference_reply": "Hi Sameer, I will find out and let you know.",
        "note": "Question-style follow-up.",
    },
    # ------------------------------------------------------------------ #
    # INFORMATIONAL (12)                                                  #
    # ------------------------------------------------------------------ #
    {
        "id": "em031", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Seminar on Agentic AI",
        "body": (
            "Dear Students,\n\nThe department is hosting a seminar on Agentic AI on "
            "August 15, 2026 at 3 PM in the seminar hall. All students are invited to attend. "
            "No registration is required."
        ),
        "expected_deadlines": ["August 15, 2026"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Announcement, no action.",
    },
    {
        "id": "em032", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Library hours",
        "body": (
            "Notice: The central library will remain open until 9 PM on weekdays from "
            "next Monday. Weekend hours are unchanged. Please plan accordingly."
        ),
        "expected_deadlines": ["next Monday"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Policy notice.",
    },
    {
        "id": "em033", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Hostel room allocation",
        "body": (
            "Dear Residents,\n\nRoom allocations for the new wing are now published on the "
            "hostel notice board. Please check your allotted room before Friday."
        ),
        "expected_deadlines": ["Friday"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Notice with a check-by date.",
    },
    {
        "id": "em034", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Exam timetable",
        "body": (
            "The end-semester exam timetable has been released. It is available on the "
            "university portal. Please verify your subject-wise schedule and report any "
            "clashes to the exam cell."
        ),
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Announcement.",
    },
    {
        "id": "em035", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "TCS placement drive",
        "body": (
            "Greetings,\n\nTCS will conduct its campus drive on Friday, August 14, 2026. "
            "Eligibility details are in the attached PDF. Keep your documents ready."
        ),
        "expected_deadlines": ["Friday", "August 14, 2026"],
        "expected_entities": ["TCS"],
        "duplicate_group": "dup_tcs",
        "reference_reply": "",
        "note": "Drive announcement; docs to keep ready.",
    },
    {
        "id": "em036", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "AI/ML Workshop",
        "body": (
            "A hands-on workshop on Machine Learning will be conducted in Lab 4 on "
            "September 2, 2026. Seats are limited and will be allotted on a first-come basis."
        ),
        "expected_deadlines": ["September 2, 2026"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Workshop info; no explicit registration action asked.",
    },
    {
        "id": "em037", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Sports day schedule",
        "body": (
            "The annual sports day will be held on the main ground from 8 AM to 4 PM on "
            "October 5, 2026. Participants must report to the sports office by 7:30 AM."
        ),
        "expected_deadlines": ["October 5, 2026"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Event notice.",
    },
    {
        "id": "em038", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Holiday list",
        "body": (
            "Please be informed that the institute will observe holidays from December 24 "
            "to January 2 on account of winter break. Regular classes resume on January 3."
        ),
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Calendar notice.",
    },
    {
        "id": "em039", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Project submission policy",
        "body": (
            "New policy: all project submissions must now be made through the e-portal. "
            "Hard copies will not be accepted from next semester onward."
        ),
        "expected_deadlines": ["next semester"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Policy change notice.",
    },
    {
        "id": "em040", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Alumni meet invitation",
        "body": (
            "The alumni association cordially invites you to the annual alumni meet on "
            "November 21, 2026 in the main auditorium. Please feel free to attend."
        ),
        "expected_deadlines": ["November 21, 2026"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Invitation, optional attendance.",
    },
    {
        "id": "em041", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Campus maintenance",
        "body": (
            "Notice: The east parking lot will be closed for maintenance this Saturday. "
            "Please use the north lot as an alternative during this period."
        ),
        "expected_deadlines": ["Saturday"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Facility notice.",
    },
    {
        "id": "em042", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Research lab newsletter",
        "body": (
            "Welcome to the June newsletter from the Data Science Lab. This edition covers "
            "our new publications, ongoing collaborations, and the upcoming reading group."
        ),
        "expected_deadlines": [],
        "expected_entities": ["Data Science Lab"],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Newsletter.",
    },
    # ------------------------------------------------------------------ #
    # LOW PRIORITY (6)                                                    #
    # ------------------------------------------------------------------ #
    {
        "id": "em043", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "Thanks!",
        "body": "Thanks for your help with the presentation today. Really appreciate it!",
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Gratitude, no action. Short message.",
    },
    {
        "id": "em044", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "Hello",
        "body": "Hi! Hope you are doing well. Let's catch up soon.",
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Casual greeting.",
    },
    {
        "id": "em045", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "Course discount",
        "body": "Get 30% off our online course this week only. Limited seats. Visit the link to learn more.",
        "expected_deadlines": ["this week"],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Promotional / marketing spam.",
    },
    {
        "id": "em046", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "FYI: new project",
        "body": "Just FYI, I started a small project on IoT this semester. Sharing the repo link in case you want to look.",
        "expected_deadlines": [],
        "expected_entities": ["IoT"],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "FYI, no action.",
    },
    {
        "id": "em047", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "Fwd: fun video",
        "body": "Hi, forwarded this fun video from last night's fest. Watch when you have time!",
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Forwarded entertainment.",
    },
    {
        "id": "em048", "category": "low_priority", "requires_reply": "no", "urgency_high": 0,
        "subject": "Hope all is well",
        "body": "Hi, just wanted to say hi and hope all is well with your preparation. Talk soon.",
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Filler / social email.",
    },
    # ------------------------------------------------------------------ #
    # DUPLICATES (2, paired with em035 and em017)                         #
    # ------------------------------------------------------------------ #
    {
        "id": "em049", "category": "informational", "requires_reply": "no", "urgency_high": 0,
        "subject": "Re: TCS placement drive",
        "body": (
            "Greetings,\n\nTCS will conduct its campus drive on Friday, August 14, 2026. "
            "Eligibility details are in the attached PDF. Keep your documents ready."
        ),
        "expected_deadlines": ["Friday", "August 14, 2026"],
        "expected_entities": ["TCS"],
        "duplicate_group": "dup_tcs",
        "reference_reply": "",
        "note": "Near-duplicate of em035 (email system duplicate: same drive re-sent).",
    },
    {
        "id": "em050", "category": "meeting_coordination", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Re: Reschedule project meeting",
        "body": (
            "Hi,\n\nCan we reschedule our project meeting to Thursday afternoon? I have a "
            "class at 2 PM on Wednesday, so Wednesday no longer works.\n\nThanks,\nNikhil"
        ),
        "expected_deadlines": ["Thursday", "Wednesday"],
        "expected_entities": ["Nikhil"],
        "duplicate_group": "dup_meeting",
        "reference_reply": "Hi Nikhil, Thursday afternoon works for me. Let me know the time.",
        "note": "Near-duplicate of em017 (email system duplicate: re-sent message).",
    },
    # ------------------------------------------------------------------ #
    # MANUAL-REVIEW CASE (paper's Section VIII escalation walkthrough)    #
    # ------------------------------------------------------------------ #
    {
        "id": "em051", "category": "follow_up", "requires_reply": "yes", "urgency_high": 0,
        "subject": "Re: Project draft",
        "body": "Following up - any update?",
        "expected_deadlines": [],
        "expected_entities": [],
        "duplicate_group": "",
        "reference_reply": "",
        "note": "Paper's escalation example: no context -> must be flagged for manual review.",
    },
]


def _validate(dataset: list) -> None:
    ids = [e["id"] for e in dataset]
    assert len(ids) == len(set(ids)), "duplicate ids!"
    assert len(dataset) == 51, f"expected 51 messages, got {len(dataset)}"
    for e in dataset:
        assert e["category"] in {
            "urgent_request", "action_request", "meeting_coordination",
            "follow_up", "informational", "low_priority",
        }, e["id"]
        assert e["requires_reply"] in ("yes", "no"), e["id"]
        assert e["urgency_high"] in (0, 1), e["id"]


def main() -> None:
    _validate(DATASET)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_path = DATA_DIR / "sample_emails.json"
    json_path.write_text(json.dumps(DATASET, indent=2), encoding="utf-8")

    csv_path = DATA_DIR / "sample_emails.csv"
    fields = [
        "id", "subject", "body", "category", "requires_reply", "urgency_high",
        "expected_deadlines", "expected_entities", "duplicate_group",
        "reference_reply", "note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for e in DATASET:
            row = dict(e)
            row["expected_deadlines"] = "; ".join(e["expected_deadlines"])
            row["expected_entities"] = ", ".join(e["expected_entities"])
            writer.writerow(row)

    print(f"Wrote {len(DATASET)} emails to {json_path}")
    print(f"Wrote CSV export to {csv_path}")


if __name__ == "__main__":
    main()
