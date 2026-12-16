"use client";
import { useEffect, useState } from "react";
import { Config, getConfig } from "./api";

let cached: Promise<Config> | null = null;

export function useConfig(): Config | null {
  const [config, setConfig] = useState<Config | null>(null);
  useEffect(() => {
    if (!cached) cached = getConfig();
    cached.then(setConfig).catch(() => {
      cached = null;
    });
  }, []);
  return config;
}
