import { NavLink } from "react-router-dom";

function Navbar() {
  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <NavLink to="/" className="brand">
          <div className="brand-mark">CDS</div>
          <div>
            <div className="brand-title">Clinical Decision Support</div>
            <div className="brand-subtitle">
              Ensemble ML Chronic Disease Framework
            </div>
          </div>
        </NavLink>

        <nav className="nav-links" aria-label="Main navigation">
          <NavLink
            to="/"
            end
            className={({ isActive }) =>
              `nav-link ${isActive ? "active" : ""}`
            }
          >
            Home
          </NavLink>
          <NavLink
            to="/heart-disease"
            className={({ isActive }) =>
              `nav-link ${isActive ? "active" : ""}`
            }
          >
            Heart Disease
          </NavLink>
          <NavLink
            to="/diabetes"
            className={({ isActive }) =>
              `nav-link ${isActive ? "active" : ""}`
            }
          >
            Diabetes
          </NavLink>
          <NavLink
            to="/ckd"
            className={({ isActive }) =>
              `nav-link ${isActive ? "active" : ""}`
            }
          >
            CKD
          </NavLink>
          <NavLink
            to="/about"
            className={({ isActive }) =>
              `nav-link ${isActive ? "active" : ""}`
            }
          >
            About
          </NavLink>
        </nav>
      </div>
    </header>
  );
}

export default Navbar;
