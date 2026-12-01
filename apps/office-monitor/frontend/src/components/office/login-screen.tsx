import { LockKeyhole, ShieldCheck } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Alert, AlertDescription, AlertIcon } from "@/components/motion/alert";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button } from "@/components/motion/button/base";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import { Input } from "@/components/motion/input";
import { api } from "@/lib/api";

interface LoginScreenProps {
  onSuccess: () => Promise<void>;
}

export function LoginScreen({ onSuccess }: LoginScreenProps) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await api.login(username.trim(), password);
      await onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "登录失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg p-6">
      <Card className="w-full max-w-md border-border-strong bg-card shadow-2xl">
        <CardHeader className="space-y-3">
          <AnimatedBadge status="info" size="sm" icon={<ShieldCheck className="size-3" />}>
            SMART OFFICE AI HUB
          </AnimatedBadge>
          <CardTitle as="h2" className="text-xl font-semibold">
            智慧办公室 AI 管理中枢
          </CardTitle>
          <CardDescription>
            实时在岗人数统计 · FunASR-Nano 语音转写与全程录音 · 本地 vLLM 纪要
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-4">
            <Input
              id="login-username"
              name="username"
              label="账号"
              value={username}
              onChange={setUsername}
              autoComplete="username"
              required
            />
            <Input
              id="login-password"
              name="password"
              type="password"
              label="访问密码"
              placeholder="请输入管理员密码"
              value={password}
              onChange={setPassword}
              autoComplete="current-password"
              required
            />
            {error && (
              <Alert variant="destructive">
                <AlertIcon />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}
            <Button
              type="submit"
              variant="primary"
              disabled={loading}
              className="w-full"
            >
              <LockKeyhole className="size-4" />
              {loading ? "正在验证..." : "登 录"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
