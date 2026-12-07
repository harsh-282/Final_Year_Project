import { BrowserRouter, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
import Footer from "./components/Footer";
import Home from "./pages/Home";
import HeartDisease from "./pages/HeartDisease";
import Diabetes from "./pages/Diabetes";
import CKD from "./pages/CKD";
import About from "./pages/About";

function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Navbar />
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/heart-disease" element={<HeartDisease />} />
            <Route path="/diabetes" element={<Diabetes />} />
            <Route path="/ckd" element={<CKD />} />
            <Route path="/about" element={<About />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </BrowserRouter>
  );
}

export default App;
