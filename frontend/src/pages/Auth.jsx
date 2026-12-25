import { useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function Auth() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { openAuthModal } = useAuth();

  useEffect(() => {
    const mode = pathname === "/signup" ? "signup" : "options";
    openAuthModal(mode);
    navigate("/", { replace: true });
  }, [pathname, openAuthModal, navigate]);

  return null;
}

export default Auth;
