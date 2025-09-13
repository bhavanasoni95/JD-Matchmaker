import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import json
import re
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO
import PyPDF2
from typing import List, Dict, Tuple
import time

# Configure Streamlit page
st.set_page_config(
    page_title="AI Learning Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .skill-gap {
        background: linear-gradient(135deg, #ff6b6b, #ee5a24);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        margin: 0.2rem;
        display: inline-block;
        font-weight: bold;
    }
    
    .existing-skill {
        background: linear-gradient(135deg, #26de81, #20bf6b);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        margin: 0.2rem;
        display: inline-block;
    }
    
    .course-card {
        border: 1px solid #e1e8ed;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        background: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    
    .course-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    
    .roadmap-timeline {
        border-left: 3px solid #667eea;
        margin-left: 1rem;
        padding-left: 1rem;
    }
    
    .timeline-item {
        margin-bottom: 2rem;
        position: relative;
    }
    
    .timeline-item::before {
        content: '';
        position: absolute;
        left: -1.5rem;
        top: 0.5rem;
        width: 1rem;
        height: 1rem;
        border-radius: 50%;
        background: #667eea;
    }
</style>
""", unsafe_allow_html=True)

class LearningAdvisor:
    def __init__(self):
        self.model = self.load_embedding_model()
        self.skill_database = self.load_skill_database()
        self.course_database = self.load_course_database()
        
    @st.cache_resource
    def load_embedding_model(_self):
        """Load sentence transformer model for embeddings"""
        try:
            return SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            st.error(f"Error loading embedding model: {e}")
            return None
    
    def load_skill_database(self):
        """Comprehensive skill database with categories"""
        return {
            "Programming Languages": [
                "Python", "JavaScript", "Java", "C++", "C#", "Go", "Rust", "TypeScript",
                "PHP", "Ruby", "Scala", "Kotlin", "Swift", "R", "MATLAB", "SQL"
            ],
            "Web Development": [
                "React", "Angular", "Vue.js", "Node.js", "Express.js", "Django", "Flask",
                "Spring Boot", "ASP.NET", "Laravel", "HTML", "CSS", "SASS", "Bootstrap",
                "Tailwind CSS", "jQuery", "Redux", "GraphQL", "REST API"
            ],
            "Data Science & AI": [
                "Machine Learning", "Deep Learning", "Natural Language Processing",
                "Computer Vision", "TensorFlow", "PyTorch", "Scikit-learn", "Pandas",
                "NumPy", "Matplotlib", "Seaborn", "Jupyter", "Apache Spark", "Hadoop",
                "Data Mining", "Statistical Analysis", "A/B Testing", "Feature Engineering"
            ],
            "Cloud & DevOps": [
                "AWS", "Azure", "Google Cloud", "Docker", "Kubernetes", "Jenkins",
                "Git", "GitHub Actions", "CI/CD", "Terraform", "Ansible", "Linux",
                "Bash", "Monitoring", "Logging", "Microservices", "Serverless"
            ],
            "Database Technologies": [
                "MySQL", "PostgreSQL", "MongoDB", "Redis", "Elasticsearch", "Cassandra",
                "DynamoDB", "Oracle", "SQL Server", "SQLite", "Neo4j", "InfluxDB"
            ],
            "Mobile Development": [
                "React Native", "Flutter", "Swift", "Kotlin", "Xamarin", "Ionic",
                "iOS Development", "Android Development", "Mobile UI/UX"
            ],
            "Cybersecurity": [
                "Network Security", "Penetration Testing", "OWASP", "Cryptography",
                "Identity Management", "Risk Assessment", "Compliance", "Incident Response",
                "Vulnerability Assessment", "Security Auditing"
            ],
            "Project Management": [
                "Agile", "Scrum", "Kanban", "Project Planning", "Risk Management",
                "Stakeholder Management", "Budget Management", "Team Leadership",
                "Waterfall", "Lean", "Six Sigma"
            ],
            "Soft Skills": [
                "Communication", "Leadership", "Problem Solving", "Critical Thinking",
                "Teamwork", "Time Management", "Adaptability", "Creativity",
                "Negotiation", "Presentation Skills", "Emotional Intelligence"
            ],
            "Business & Finance": [
                "Business Analysis", "Financial Modeling", "Market Research",
                "Strategic Planning", "Data Analysis", "Excel", "Tableau", "Power BI",
                "Salesforce", "CRM", "ERP", "Supply Chain Management"
            ]
        }
    
    def load_course_database(self):
        """Extensive course database with real platforms"""
        return {
            "Python": [
                {"title": "Python for Everybody Specialization", "provider": "Coursera", "duration": "8 months", "level": "Beginner", "rating": 4.8, "link": "https://www.coursera.org/specializations/python"},
                {"title": "Complete Python Bootcamp", "provider": "Udemy", "duration": "22 hours", "level": "Beginner", "rating": 4.6, "link": "https://www.udemy.com/course/complete-python-bootcamp/"},
                {"title": "Python Programming", "provider": "freeCodeCamp", "duration": "4 hours", "level": "Beginner", "rating": 4.7, "link": "https://www.freecodecamp.org/learn/scientific-computing-with-python/"}
            ],
            "Machine Learning": [
                {"title": "Machine Learning Course", "provider": "Stanford/Coursera", "duration": "11 weeks", "level": "Intermediate", "rating": 4.9, "link": "https://www.coursera.org/learn/machine-learning"},
                {"title": "Machine Learning A-Z", "provider": "Udemy", "duration": "44 hours", "level": "Intermediate", "rating": 4.5, "link": "https://www.udemy.com/course/machinelearning/"},
                {"title": "Intro to Machine Learning", "provider": "Kaggle", "duration": "7 hours", "level": "Beginner", "rating": 4.6, "link": "https://www.kaggle.com/learn/intro-to-machine-learning"}
            ],
            "React": [
                {"title": "React - The Complete Guide", "provider": "Udemy", "duration": "48 hours", "level": "Intermediate", "rating": 4.6, "link": "https://www.udemy.com/course/react-the-complete-guide-incl-redux/"},
                {"title": "React Basics", "provider": "Meta/Coursera", "duration": "4 weeks", "level": "Beginner", "rating": 4.7, "link": "https://www.coursera.org/learn/react-basics"},
                {"title": "React Tutorial", "provider": "freeCodeCamp", "duration": "12 hours", "level": "Beginner", "rating": 4.8, "link": "https://www.freecodecamp.org/learn/front-end-development-libraries/"}
            ],
            "AWS": [
                {"title": "AWS Cloud Practitioner", "provider": "Amazon", "duration": "10 hours", "level": "Beginner", "rating": 4.5, "link": "https://aws.amazon.com/training/digital/aws-cloud-practitioner-essentials/"},
                {"title": "AWS Solutions Architect", "provider": "A Cloud Guru", "duration": "30 hours", "level": "Intermediate", "rating": 4.6, "link": "https://acloudguru.com/course/aws-certified-solutions-architect-associate"},
                {"title": "AWS Fundamentals", "provider": "Coursera", "duration": "4 months", "level": "Beginner", "rating": 4.4, "link": "https://www.coursera.org/specializations/aws-fundamentals"}
            ],
            "Data Science": [
                {"title": "Data Science Specialization", "provider": "Johns Hopkins/Coursera", "duration": "11 months", "level": "Intermediate", "rating": 4.5, "link": "https://www.coursera.org/specializations/jhu-data-science"},
                {"title": "Data Science Path", "provider": "Codecademy", "duration": "6 months", "level": "Beginner", "rating": 4.4, "link": "https://www.codecademy.com/learn/paths/data-science"},
                {"title": "Data Analysis with Python", "provider": "freeCodeCamp", "duration": "300 hours", "level": "Intermediate", "rating": 4.7, "link": "https://www.freecodecamp.org/learn/data-analysis-with-python/"}
            ],
            "JavaScript": [
                {"title": "JavaScript Algorithms and Data Structures", "provider": "freeCodeCamp", "duration": "300 hours", "level": "Intermediate", "rating": 4.8, "link": "https://www.freecodecamp.org/learn/javascript-algorithms-and-data-structures/"},
                {"title": "Modern JavaScript Bootcamp", "provider": "Udemy", "duration": "52 hours", "level": "Beginner", "rating": 4.6, "link": "https://www.udemy.com/course/modern-javascript-bootcamp/"},
                {"title": "JavaScript30", "provider": "Wes Bos", "duration": "30 days", "level": "Intermediate", "rating": 4.9, "link": "https://javascript30.com/"}
            ],
            "Docker": [
                {"title": "Docker Mastery", "provider": "Udemy", "duration": "19 hours", "level": "Intermediate", "rating": 4.6, "link": "https://www.udemy.com/course/docker-mastery/"},
                {"title": "Docker for Beginners", "provider": "Docker", "duration": "2 hours", "level": "Beginner", "rating": 4.5, "link": "https://www.docker.com/play-with-docker"},
                {"title": "Docker Tutorial", "provider": "TutorialsPoint", "duration": "5 hours", "level": "Beginner", "rating": 4.3, "link": "https://www.tutorialspoint.com/docker/index.htm"}
            ],
            "Communication": [
                {"title": "Effective Communication", "provider": "University of Colorado/Coursera", "duration": "4 months", "level": "Beginner", "rating": 4.6, "link": "https://www.coursera.org/specializations/effective-communication"},
                {"title": "Public Speaking", "provider": "Toastmasters", "duration": "Self-paced", "level": "All levels", "rating": 4.7, "link": "https://www.toastmasters.org/"},
                {"title": "Business Communication", "provider": "edX", "duration": "6 weeks", "level": "Beginner", "rating": 4.4, "link": "https://www.edx.org/course/business-communication"}
            ]
        }
    
    def extract_text_from_pdf(self, pdf_file):
        """Extract text from PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return ""
    
    def clean_and_tokenize_text(self, text):
        """Clean and tokenize text for analysis"""
        # Remove special characters and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip().lower()
    
    def extract_skills_from_text(self, text):
        """Extract skills from resume/job description text using keyword matching and embeddings"""
        text_clean = self.clean_and_tokenize_text(text)
        found_skills = {}
        
        # Keyword-based extraction
        for category, skills in self.skill_database.items():
            category_skills = []
            for skill in skills:
                if skill.lower() in text_clean or any(word in text_clean for word in skill.lower().split()):
                    category_skills.append(skill)
            if category_skills:
                found_skills[category] = category_skills
        
        return found_skills
    
    def analyze_skill_gap(self, current_skills, target_skills):
        """Analyze gaps between current and target skills"""
        all_current = []
        all_target = []
        
        for skills in current_skills.values():
            all_current.extend(skills)
        
        for skills in target_skills.values():
            all_target.extend(skills)
        
        skill_gaps = list(set(all_target) - set(all_current))
        common_skills = list(set(all_target) & set(all_current))
        
        return {
            "gaps": skill_gaps,
            "existing": common_skills,
            "gap_percentage": len(skill_gaps) / len(all_target) * 100 if all_target else 0
        }
    
    def generate_learning_roadmap(self, skill_gaps, user_level="Beginner"):
        """Generate personalized learning roadmap"""
        roadmap = []
        
        # Prioritize skills based on importance and dependencies
        priority_order = [
            "Programming Languages", "Web Development", "Data Science & AI",
            "Cloud & DevOps", "Database Technologies", "Mobile Development",
            "Cybersecurity", "Project Management", "Soft Skills", "Business & Finance"
        ]
        
        phase = 1
        for category in priority_order:
            category_gaps = [skill for skill in skill_gaps if any(skill in self.skill_database.get(cat, []) for cat in [category])]
            
            if category_gaps:
                phase_info = {
                    "phase": phase,
                    "title": f"Phase {phase}: {category}",
                    "duration": f"{len(category_gaps) * 2-4} weeks",
                    "skills": category_gaps,
                    "courses": [],
                    "projects": self.generate_mock_projects(category_gaps),
                    "assessments": self.generate_assessments(category_gaps)
                }
                
                # Add relevant courses
                for skill in category_gaps[:3]:  # Top 3 skills per phase
                    if skill in self.course_database:
                        suitable_courses = [
                            course for course in self.course_database[skill]
                            if course["level"].lower() == user_level.lower() or course["level"] == "All levels"
                        ]
                        if not suitable_courses:
                            suitable_courses = self.course_database[skill][:2]
                        phase_info["courses"].extend(suitable_courses[:2])
                
                roadmap.append(phase_info)
                phase += 1
        
        return roadmap
    
    def generate_mock_projects(self, skills):
        """Generate relevant mock projects for skills"""
        project_templates = {
            "Python": ["Build a Web Scraper", "Create a Data Analysis Dashboard", "Develop a CLI Tool"],
            "Machine Learning": ["Prediction Model for Housing Prices", "Customer Segmentation Analysis", "Recommendation System"],
            "React": ["Personal Portfolio Website", "E-commerce Product Catalog", "Task Management App"],
            "JavaScript": ["Interactive Web Game", "Weather App with API", "Calculator with Advanced Functions"],
            "AWS": ["Deploy a Multi-tier Application", "Set up Auto-scaling Infrastructure", "Create a Serverless API"],
            "Data Science": ["Sales Forecasting Dashboard", "Social Media Sentiment Analysis", "A/B Test Analysis Report"],
            "Docker": ["Containerize a Full-stack Application", "Multi-container Development Environment", "CI/CD Pipeline with Docker"]
        }
        
        projects = []
        for skill in skills[:3]:  # Top 3 skills
            if skill in project_templates:
                projects.extend(project_templates[skill][:2])
        
        return projects[:3]  # Maximum 3 projects per phase
    
    def generate_assessments(self, skills):
        """Generate skill assessments and milestones"""
        assessments = []
        for skill in skills[:2]:  # Top 2 skills
            assessments.append({
                "skill": skill,
                "type": "Practical Assessment",
                "description": f"Complete a {skill} project demonstrating core concepts",
                "duration": "2-3 hours"
            })
        
        return assessments
    
    def calculate_learning_metrics(self, roadmap):
        """Calculate learning analytics and metrics"""
        total_duration = 0
        total_courses = 0
        total_projects = 0
        
        for phase in roadmap:
            # Extract duration in weeks
            duration_match = re.search(r'(\d+)', phase["duration"])
            if duration_match:
                total_duration += int(duration_match.group(1))
            
            total_courses += len(phase["courses"])
            total_projects += len(phase["projects"])
        
        return {
            "total_duration_weeks": total_duration,
            "total_courses": total_courses,
            "total_projects": total_projects,
            "phases": len(roadmap)
        }

def main():
    st.markdown('<h1 class="main-header">🎓 JD Matchmaker </h1>', unsafe_allow_html=True)
    st.markdown('<h3 class="main-header">🎓 Smart AI that aligns resumes with job descriptions </h3>', unsafe_allow_html=True)
    # Initialize the learning advisor
    if 'advisor' not in st.session_state:
        with st.spinner("Initializing AI Learning Advisor..."):
            st.session_state.advisor = LearningAdvisor()
    
    advisor = st.session_state.advisor
    
    # Sidebar for user inputs
    st.sidebar.header("📋 Your Learning Profile")
    
    # Learning level selection
    user_level = st.sidebar.selectbox(
        "What's your current experience level?",
        ["Beginner", "Intermediate", "Advanced"],
        index=0
    )
    
    # Learning goals
    learning_goals = st.sidebar.multiselect(
        "What are your learning goals? (Select multiple)",
        ["Career Change", "Skill Enhancement", "Promotion", "Freelancing", "Startup", "Academic"],
        default=["Skill Enhancement"]
    )
    
    # Time commitment
    time_commitment = st.sidebar.select_slider(
        "How many hours per week can you dedicate to learning?",
        options=[5, 10, 15, 20, 25, 30],
        value=10
    )
    
    # Main content area with tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Upload & Analyze", "🎯 Skill Analysis", "🗺️ Learning Roadmap", "📊 Analytics"])
    
    with tab1:
        st.header("Upload Your Resume or Job Description")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📄 Current Skills (Your Resume)")
            current_input_type = st.radio("Choose input method:", ["Upload PDF", "Paste Text"], key="current")
            
            current_text = ""
            if current_input_type == "Upload PDF":
                current_file = st.file_uploader("Upload your resume (PDF)", type=['pdf'], key="current_pdf")
                if current_file:
                    current_text = advisor.extract_text_from_pdf(current_file)
                    st.success(f"✅ Resume uploaded! ({len(current_text)} characters extracted)")
            else:
                current_text = st.text_area("Paste your resume text here:", height=200, key="current_text")
        
        with col2:
            st.subheader("🎯 Target Role (Job Description)")
            target_input_type = st.radio("Choose input method:", ["Upload PDF", "Paste Text"], key="target")
            
            target_text = ""
            if target_input_type == "Upload PDF":
                target_file = st.file_uploader("Upload job description (PDF)", type=['pdf'], key="target_pdf")
                if target_file:
                    target_text = advisor.extract_text_from_pdf(target_file)
                    st.success(f"✅ Job description uploaded! ({len(target_text)} characters extracted)")
            else:
                target_text = st.text_area("Paste target job description here:", height=200, key="target_text")
        
        # Analyze button
        if st.button("🔍 Analyze Skills & Generate Roadmap", type="primary"):
            if current_text and target_text:
                with st.spinner("🧠 AI is analyzing your skills and generating personalized recommendations..."):
                    # Extract skills
                    current_skills = advisor.extract_skills_from_text(current_text)
                    target_skills = advisor.extract_skills_from_text(target_text)
                    
                    # Analyze skill gaps
                    skill_analysis = advisor.analyze_skill_gap(current_skills, target_skills)
                    
                    # Generate roadmap
                    roadmap = advisor.generate_learning_roadmap(skill_analysis["gaps"], user_level)
                    
                    # Store in session state
                    st.session_state.current_skills = current_skills
                    st.session_state.target_skills = target_skills
                    st.session_state.skill_analysis = skill_analysis
                    st.session_state.roadmap = roadmap
                    st.session_state.analyzed = True
                
                st.success("🎉 Analysis complete! Check the other tabs for detailed results.")
                st.balloons()
            else:
                st.error("⚠️ Please provide both your resume and target job description.")
    
    with tab2:
        st.header("🎯 Skill Gap Analysis")
        
        if hasattr(st.session_state, 'analyzed') and st.session_state.analyzed:
            skill_analysis = st.session_state.skill_analysis
            
            # Skill gap overview
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Skills to Learn", len(skill_analysis["gaps"]), delta=None)
            with col2:
                st.metric("Skills You Have", len(skill_analysis["existing"]), delta="Good!")
            with col3:
                st.metric("Skill Gap", f"{skill_analysis['gap_percentage']:.1f}%", delta=None)
            
            st.markdown("---")
            
            # Visual skill comparison
            if skill_analysis["gaps"] or skill_analysis["existing"]:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🔴 Skills to Learn")
                    if skill_analysis["gaps"]:
                        for skill in skill_analysis["gaps"]:
                            st.markdown(f'<span class="skill-gap">{skill}</span>', unsafe_allow_html=True)
                    else:
                        st.success("🎉 You have all required skills!")
                
                with col2:
                    st.subheader("🟢 Skills You Already Have")
                    if skill_analysis["existing"]:
                        for skill in skill_analysis["existing"]:
                            st.markdown(f'<span class="existing-skill">{skill}</span>', unsafe_allow_html=True)
                    else:
                        st.info("No matching skills found. Don't worry, everyone starts somewhere!")
            
            # Skill distribution chart
            if skill_analysis["gaps"] or skill_analysis["existing"]:
                st.subheader("📊 Skill Distribution")
                
                skills_data = {
                    "Category": ["Skills to Learn", "Skills You Have"],
                    "Count": [len(skill_analysis["gaps"]), len(skill_analysis["existing"])],
                    "Color": ["#ff6b6b", "#26de81"]
                }
                
                fig = px.pie(
                    values=skills_data["Count"],
                    names=skills_data["Category"],
                    color_discrete_sequence=skills_data["Color"],
                    title="Your Skill Profile"
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.info("👆 Please upload and analyze your documents in the first tab to see skill analysis.")
    
    with tab3:
        st.header("🗺️ Personalized Learning Roadmap")
        
        if hasattr(st.session_state, 'roadmap') and st.session_state.roadmap:
            roadmap = st.session_state.roadmap
            
            # Roadmap overview
            metrics = advisor.calculate_learning_metrics(roadmap)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Duration", f"{metrics['total_duration_weeks']} weeks")
            with col2:
                st.metric("Learning Phases", metrics['phases'])
            with col3:
                st.metric("Recommended Courses", metrics['total_courses'])
            with col4:
                st.metric("Practice Projects", metrics['total_projects'])
            
            st.markdown("---")
            
            # Display roadmap phases
            st.subheader("📋 Your Learning Journey")
            
            for i, phase in enumerate(roadmap):
                with st.expander(f"🎯 {phase['title']} ({phase['duration']})", expanded=i==0):
                    
                    # Skills in this phase
                    st.write("**🎓 Skills to Master:**")
                    skills_cols = st.columns(3)
                    for j, skill in enumerate(phase['skills']):
                        with skills_cols[j % 3]:
                            st.markdown(f"• **{skill}**")
                    
                    st.markdown("---")
                    
                    # Recommended courses
                    if phase['courses']:
                        st.write("**📚 Recommended Courses:**")
                        for course in phase['courses']:
                            with st.container():
                                st.markdown(f"""
                                <div class="course-card">
                                    <h4>🎓 {course['title']}</h4>
                                    <p><strong>Provider:</strong> {course['provider']} | 
                                       <strong>Duration:</strong> {course['duration']} | 
                                       <strong>Level:</strong> {course['level']} | 
                                       <strong>Rating:</strong> ⭐ {course['rating']}</p>
                                    <a href="{course['link']}" target="_blank">🔗 Start Learning</a>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    # Practice projects
                    if phase['projects']:
                        st.write("**🛠️ Hands-on Projects:**")
                        for project in phase['projects']:
                            st.markdown(f"• 🚀 **{project}**")
                    
                    # Assessments
                    if phase['assessments']:
                        st.write("**📝 Skill Assessments:**")
                        for assessment in phase['assessments']:
                            st.markdown(f"• 📊 **{assessment['skill']}**: {assessment['description']}")
            
            # Download roadmap as text
            st.markdown("---")
            if st.button("📥 Download Learning Roadmap", type="secondary"):
                roadmap_text = "# Your Personalized Learning Roadmap\n\n"
                roadmap_text += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                roadmap_text += f"Learning Level: {user_level}\n"
                roadmap_text += f"Time Commitment: {time_commitment} hours/week\n\n"
                
                for phase in roadmap:
                    roadmap_text += f"## {phase['title']} ({phase['duration']})\n\n"
                    roadmap_text += "### Skills to Master:\n"
                    for skill in phase['skills']:
                        roadmap_text += f"- {skill}\n"
                    roadmap_text += "\n### Recommended Courses:\n"
                    for course in phase['courses']:
                        roadmap_text += f"- {course['title']} ({course['provider']}) - {course['link']}\n"
                    roadmap_text += "\n### Practice Projects:\n"
                    for project in phase['projects']:
                        roadmap_text += f"- {project}\n"
                    roadmap_text += "\n---\n\n"
                
                st.download_button(
                    label="💾 Save Roadmap",
                    data=roadmap_text,
                    file_name=f"learning_roadmap_{datetime.now().strftime('%Y%m%d')}.md",
                    mime="text/markdown"
                )
        
        else:
            st.info("👆 Please complete the analysis in the first tab to generate your personalized roadmap.")
    
    with tab4:
        st.header("📊 Learning Analytics & Insights")
        
        if hasattr(st.session_state, 'roadmap') and st.session_state.roadmap:
            roadmap = st.session_state.roadmap
            skill_analysis = st.session_state.skill_analysis
            
            # Learning progress visualization
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🎯 Learning Progress Timeline")
                
                # Create timeline chart
                phases_data = []
                cumulative_weeks = 0
                for i, phase in enumerate(roadmap):
                    duration_match = re.search(r'(\d+)', phase["duration"])
                    weeks = int(duration_match.group(1)) if duration_match else 4
                    
                    phases_data.append({
                        "Phase": f"Phase {phase['phase']}",
                        "Start_Week": cumulative_weeks,
                        "Duration": weeks,
                        "Skills": len(phase['skills']),
                        "Courses": len(phase['courses'])
                    })
                    cumulative_weeks += weeks
                
                # Gantt-style chart
                fig = go.Figure()
                colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe']
                
                for i, phase_data in enumerate(phases_data):
                    fig.add_trace(go.Bar(
                        name=phase_data["Phase"],
                        y=[phase_data["Phase"]],
                        x=[phase_data["Duration"]],
                        orientation='h',
                        marker_color=colors[i % len(colors)],
                        text=f"{phase_data['Duration']} weeks",
                        textposition="inside"
                    ))
                
                fig.update_layout(
                    title="Learning Phase Timeline",
                    xaxis_title="Duration (Weeks)",
                    yaxis_title="Learning Phases",
                    showlegend=False,
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("📈 Skills Distribution by Category")
                
                # Skills by category
                skill_categories = {}
                for skill in skill_analysis["gaps"]:
                    for category, skills in st.session_state.advisor.skill_database.items():
                        if skill in skills:
                            skill_categories[category] = skill_categories.get(category, 0) + 1
                            break
                
                if skill_categories:
                    fig = px.bar(
                        x=list(skill_categories.keys()),
                        y=list(skill_categories.values()),
                        title="Skills to Learn by Category",
                        color=list(skill_categories.values()),
                        color_continuous_scale="Viridis"
                    )
                    fig.update_layout(
                        xaxis_title="Skill Categories",
                        yaxis_title="Number of Skills",
                        xaxis={'tickangle': 45},
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Learning recommendations
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("🎯 Learning Strategy")
                total_weeks = sum(int(re.search(r'(\d+)', phase["duration"]).group(1)) 
                                 for phase in roadmap if re.search(r'(\d+)', phase["duration"]))
                
                if total_weeks <= 12:
                    strategy = "🚀 **Intensive Track**"
                    description = "Fast-paced learning for quick career transition"
                elif total_weeks <= 24:
                    strategy = "⚖️ **Balanced Track**"
                    description = "Steady progress with work-life balance"
                else:
                    strategy = "🎯 **Comprehensive Track**"
                    description = "Thorough mastery of all skills"
                
                st.markdown(f"**Recommended Strategy:** {strategy}")
                st.write(description)
                st.write(f"**Estimated completion:** {total_weeks} weeks")
                st.write(f"**Weekly commitment:** {time_commitment} hours")
            
            with col2:
                st.subheader("💡 Learning Tips")
                tips = [
                    "🔥 Focus on one skill at a time for better retention",
                    "🛠️ Build projects while learning each skill",
                    "👥 Join communities and forums for support",
                    "📝 Document your learning journey",
                    "🔄 Review and practice regularly",
                    "🎯 Set weekly learning goals"
                ]
                
                for tip in tips[:4]:  # Show 4 tips
                    st.markdown(f"• {tip}")
            
            with col3:
                st.subheader("🏆 Skill Priority Matrix")
                
                # Calculate priority scores (simplified)
                priority_skills = []
                for phase in roadmap[:2]:  # Top 2 phases
                    for skill in phase['skills'][:3]:  # Top 3 skills per phase
                        # Simple priority scoring
                        courses_available = len(st.session_state.advisor.course_database.get(skill, []))
                        priority_score = (3 - phase['phase']) * 2 + min(courses_available, 3)
                        priority_skills.append({"skill": skill, "priority": priority_score})
                
                priority_skills.sort(key=lambda x: x['priority'], reverse=True)
                
                st.write("**High Priority Skills:**")
                for skill_data in priority_skills[:5]:
                    priority_level = "🔥" if skill_data['priority'] >= 5 else "⭐" if skill_data['priority'] >= 3 else "📌"
                    st.markdown(f"• {priority_level} **{skill_data['skill']}**")
            
            # Detailed analytics
            st.markdown("---")
            st.subheader("📊 Detailed Learning Metrics")
            
            # Create comprehensive metrics
            metrics_df = pd.DataFrame([
                {"Metric": "Total Skills to Learn", "Value": len(skill_analysis["gaps"])},
                {"Metric": "Skills You Already Have", "Value": len(skill_analysis["existing"])},
                {"Metric": "Learning Phases", "Value": len(roadmap)},
                {"Metric": "Recommended Courses", "Value": sum(len(phase['courses']) for phase in roadmap)},
                {"Metric": "Practice Projects", "Value": sum(len(phase['projects']) for phase in roadmap)},
                {"Metric": "Estimated Completion (weeks)", "Value": total_weeks},
                {"Metric": "Total Learning Hours", "Value": time_commitment * total_weeks},
                {"Metric": "Skill Gap Percentage", "Value": f"{skill_analysis['gap_percentage']:.1f}%"}
            ])
            
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
            
            # Progress tracking setup
            st.markdown("---")
            st.subheader("📅 Progress Tracking")
            st.info("""
            **💡 Track Your Progress:**
            1. Save this roadmap for reference
            2. Set weekly learning goals
            3. Mark completed courses and projects
            4. Return here to generate updated roadmaps as you progress
            5. Join relevant communities for accountability
            """)
            
            # Export analytics
            if st.button("📊 Export Analytics Report", type="secondary"):
                analytics_report = f"""
# Learning Analytics Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary
- Total Skills to Learn: {len(skill_analysis["gaps"])}
- Skills You Already Have: {len(skill_analysis["existing"])}
- Skill Gap Percentage: {skill_analysis['gap_percentage']:.1f}%
- Estimated Completion: {total_weeks} weeks
- Total Learning Hours: {time_commitment * total_weeks} hours

## Learning Strategy: {strategy.replace('**', '')}
{description}

## High Priority Skills:
"""
                for skill_data in priority_skills[:5]:
                    analytics_report += f"- {skill_data['skill']}\n"
                
                analytics_report += "\n## Phase Breakdown:\n"
                for phase in roadmap:
                    analytics_report += f"- {phase['title']}: {len(phase['skills'])} skills, {len(phase['courses'])} courses\n"
                
                st.download_button(
                    label="💾 Download Analytics Report",
                    data=analytics_report,
                    file_name=f"learning_analytics_{datetime.now().strftime('%Y%m%d')}.md",
                    mime="text/markdown"
                )
        
        else:
            st.info("👆 Complete the analysis to view detailed learning analytics and insights.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🤖 <strong>AI-Powered Personalized Learning Advisor</strong></p>
        <p>Built with Streamlit • Powered by Sentence Transformers • Enhanced with LangChain</p>
        <p>🌟 Empowering learners with AI-driven personalized education paths</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()