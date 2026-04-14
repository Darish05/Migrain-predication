import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_URL?.toString() || "http://localhost:8000";

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
});

export type PatientInput = {
  age: number;
  gender: number;
  sleep_hours: number;
  sleep_quality: number;
  stress_level: number;
  hydration: number;
  exercise: number;
  screen_time: number;
  caffeine_intake: number;
  alcohol_intake: number;
  weather_changes: number;
  menstrual_cycle: number;
  dehydration: number;
  bright_light: number;
  loud_noises: number;
  strong_smells: number;
  missed_meals: number;
  specific_foods: number;
  physical_activity: number;
  neck_pain: number;
  weather_pressure: number;
  humidity: number;
  temperature_change: number;
};
