import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AuthProvider } from "./context/AuthContext";
import Navbar from "./components/Navbar";
import Footer from "./components/Footer";
import AuthModal from "./components/AuthModal";
import AiAssistant from "./components/AiAssistant";
import Home from "./pages/Home";
import HeartDisease from "./pages/HeartDisease";
import Diabetes from "./pages/Diabetes";
import CKD from "./pages/CKD";
import History from "./pages/History";
import About from "./pages/About";
import Auth from "./pages/Auth";

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="app-shell">
          <Navbar />
          <main className="main-content">
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/heart-disease" element={<HeartDisease />} />
              <Route path="/diabetes" element={<Diabetes />} />
              <Route path="/ckd" element={<CKD />} />
              <Route path="/history" element={<History />} />
              <Route path="/about" element={<About />} />
              <Route path="/auth" element={<Auth />} />
              <Route path="/signin" element={<Auth />} />
              <Route path="/signup" element={<Auth />} />
            </Routes>
          </main>
          <Footer />
          <AuthModal />
          <AiAssistant />
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
